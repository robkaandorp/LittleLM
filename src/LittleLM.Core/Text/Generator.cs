using System.Runtime.InteropServices;
using System.Text;

namespace LittleLM.Core;

/// <summary>
/// The loop around the network: run the model on the tokens so far, take its prediction for the *next*
/// token, pick one, append it, repeat. Design §4.2, the other half of the asymmetry: training is parallel
/// over positions, generation is one token at a time because each step depends on the one before.
/// </summary>
public static class Generator
{
    /// <summary>
    /// Generates <paramref name="maxTokens"/> characters after <paramref name="prompt"/> and returns prompt
    /// and continuation together. Each step is one forward pass over the last <c>ContextLength</c> tokens
    /// (a longer prompt is truncated to those; the model cannot see further back).
    /// </summary>
    /// <param name="random">Source of the draws; with <see cref="SamplingOptions.Greedy"/> it is not used.</param>
    /// <param name="onToken">Called with each generated character as it is produced, for live output.</param>
    /// <exception cref="ArgumentException">The prompt contains a character the tokenizer does not know.</exception>
    public static string Generate(Gpt model, Tokenizer tokenizer, string prompt, int maxTokens, Random random, SamplingOptions options, Action<char>? onToken = null)
    {
        if (maxTokens < 0)
        {
            throw new ArgumentException($"Cannot generate {maxTokens} tokens.");
        }

        var ids = new List<int>(tokenizer.Encode(prompt));
        var generated = new StringBuilder();
        using var _ = GradMode.NoGrad();
        var context = model.Config.ContextLength;
        var vocab = model.Config.VocabSize;
        var buffer = new int[context];
        for (var i = 0; i < maxTokens; i++)
        {
            var window = Window(ids, buffer, context);
            var logits = model.Forward(window, 1);
            var last = logits.Data.AsSpan(logits.Data.Length - vocab, vocab);
            var next = options.Temperature <= 0f
                ? Sampler.ArgMax(last)
                : Sampler.Draw(Sampler.Probabilities(last, options), random);
            var c = tokenizer.CharOf(next);
            ids.Add(next);
            generated.Append(c);
            onToken?.Invoke(c);
        }

        return prompt + generated;
    }

    /// <summary>
    /// The model's next-token distribution at the end of <paramref name="prompt"/>, as probabilities under
    /// <paramref name="options"/>: what <see cref="Generate"/> draws from at its first step.
    /// </summary>
    public static float[] NextTokenDistribution(Gpt model, ReadOnlySpan<int> prompt, SamplingOptions options)
    {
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
