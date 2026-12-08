using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text;

namespace LittleLM.Core;

/// <summary>
/// What the generation loop actually did. M10 makes the per-token cost visible: a prompt is
/// prefilled once, then decoded one position at a time from the KV cache. If the window outgrows
/// the model's absolute-position table, later tokens fall back to a whole-window pass.
/// </summary>
/// <param name="PrefillTokens">Prompt positions processed in the one cached prefill pass.</param>
/// <param name="CachedDecodeTokens">New characters produced by one-position decode passes.</param>
/// <param name="WholeWindowTokens">New characters produced by the sliding-window fallback.</param>
/// <param name="Prefill">Time spent in prefill (0 when the cache was disabled).</param>
/// <param name="Decode">Time spent in cached decode passes.</param>
/// <param name="WholeWindow">Time spent in whole-window forward passes.</param>
public readonly record struct GenerationReport(
    int PrefillTokens,
    int CachedDecodeTokens,
    int WholeWindowTokens,
    TimeSpan Prefill,
    TimeSpan Decode,
    TimeSpan WholeWindow)
{
    /// <summary>True when generation used the cache at all, even if later tokens used the fallback.</summary>
    public bool UsedKvCache => PrefillTokens > 0 || CachedDecodeTokens > 0;
}

/// <summary>
/// The loop around the network: run the model on the tokens so far, take its prediction for the *next*
/// token, pick one, append it, repeat. Design §4.2, the other half of the asymmetry: training is parallel
/// over positions, generation is one token at a time because each step depends on the one before.
/// </summary>
public static class Generator
{
    /// <summary>
    /// Generates <paramref name="maxTokens"/> characters after <paramref name="prompt"/> and returns prompt
    /// and continuation together. Each step uses the last <c>ContextLength</c> tokens (a longer prompt
    /// is truncated to those; the model cannot see further back).
    /// </summary>
    /// <param name="random">Source of the draws; with <see cref="SamplingOptions.Greedy"/> it is not used.</param>
    /// <param name="onToken">Called with each generated character as it is produced, for live output.</param>
    /// <param name="useKvCache">
    /// True (the M10 default) prefills the prompt once and decodes each character from the KV cache.
    /// False is the M8 loop: one whole-context forward pass per character, kept as the reference path.
    /// </param>
    /// <param name="onReport">Called once with how the work was split between prefill, decode and fallback.</param>
    /// <exception cref="ArgumentException">The prompt contains a character the tokenizer does not know.</exception>
    public static string Generate(
        Gpt model,
        Tokenizer tokenizer,
        string prompt,
        int maxTokens,
        Random random,
        SamplingOptions options,
        Action<char>? onToken = null,
        bool useKvCache = true,
        Action<GenerationReport>? onReport = null)
    {
        if (maxTokens < 0)
        {
            throw new ArgumentException($"Cannot generate {maxTokens} tokens.");
        }

        var ids = new List<int>(tokenizer.Encode(prompt));
        if (maxTokens > 0 && ids.Count == 0)
        {
            throw new ArgumentException(
                "Character-level generation needs at least one prompt character to condition on.", nameof(prompt));
        }

        var generated = new StringBuilder();
        using var _ = GradMode.NoGrad();
        var context = model.Config.ContextLength;
        var vocab = model.Config.VocabSize;
        var buffer = new int[context];
        var cache = useKvCache ? model.NewCache() : null;
        var prefillTokens = 0;
        var cachedDecodeTokens = 0;
        var wholeWindowTokens = 0;
        var prefillTicks = 0L;
        var decodeTicks = 0L;
        var wholeTicks = 0L;
        for (var i = 0; i < maxTokens; i++)
        {
            var window = Window(ids, buffer, context);
            ReadOnlySpan<float> last;
            if (cache is not null && cache.Length == 0)
            {
                var start = Stopwatch.GetTimestamp();
                var logits = model.ForwardCached(window, cache);
                prefillTicks += Stopwatch.GetTimestamp() - start;
                prefillTokens += window.Length;
                last = logits.Data.AsSpan(logits.Data.Length - vocab, vocab);
            }
            else if (cache is not null && !cache.IsFull)
            {
                var start = Stopwatch.GetTimestamp();
                var logits = model.ForwardCached(new[] { ids[^1] }, cache);
                decodeTicks += Stopwatch.GetTimestamp() - start;
                cachedDecodeTokens++;
                last = logits.Data.AsSpan(logits.Data.Length - vocab, vocab);
            }
            else
            {
                var start = Stopwatch.GetTimestamp();
                var logits = model.Forward(window, 1);
                wholeTicks += Stopwatch.GetTimestamp() - start;
                wholeWindowTokens++;
                last = logits.Data.AsSpan(logits.Data.Length - vocab, vocab);
            }

            var next = options.Temperature <= 0f
                ? Sampler.ArgMax(last)
                : Sampler.Draw(Sampler.Probabilities(last, options), random);
            var c = tokenizer.CharOf(next);
            ids.Add(next);
            generated.Append(c);
            onToken?.Invoke(c);
        }

        onReport?.Invoke(new GenerationReport(
            prefillTokens,
            cachedDecodeTokens,
            wholeWindowTokens,
            Stopwatch.GetElapsedTime(0, prefillTicks),
            Stopwatch.GetElapsedTime(0, decodeTicks),
            Stopwatch.GetElapsedTime(0, wholeTicks)));
        return prompt + generated;
    }

    /// <summary>
    /// The model's next-token distribution at the end of <paramref name="prompt"/>, as probabilities under
    /// <paramref name="options"/>: what <see cref="Generate"/> draws from at its first step.
    /// </summary>
    public static float[] NextTokenDistribution(Gpt model, ReadOnlySpan<int> prompt, SamplingOptions options)
    {
        if (prompt.Length == 0)
        {
            throw new ArgumentException("The next-token distribution needs at least one prompt token.", nameof(prompt));
        }

        var context = Math.Min(prompt.Length, model.Config.ContextLength);
        var window = prompt[^context..].ToArray();
        using var _ = GradMode.NoGrad();
        var logits = model.Forward(window, 1);
        var vocab = model.Config.VocabSize;
        return Sampler.Probabilities(logits.Data.AsSpan(logits.Data.Length - vocab, vocab), options);
    }

    private static ReadOnlySpan<int> Window(List<int> ids, int[] buffer, int context)
    {
        if (ids.Count <= context)
        {
            return CollectionsMarshal.AsSpan(ids);
        }

        ids.CopyTo(ids.Count - context, buffer, 0, context);
        return buffer;
    }
}
