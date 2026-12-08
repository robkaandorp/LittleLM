namespace LittleLM.Core;

/// <summary>
/// The measurements of a model on text it did not train on.
/// </summary>
/// <param name="MeanLoss">Mean next-token cross-entropy, weighted by the number of positions in each batch.</param>
/// <param name="Perplexity"><c>exp(MeanLoss)</c>: the effective branching factor the model sees.</param>
/// <param name="Tokens">Number of next-token predictions scored.</param>
/// <param name="Batches">Number of batches scored.</param>
/// <param name="Top1Accuracy">Fraction of positions whose most likely token is the actual next token.</param>
public readonly record struct EvaluationResult(float MeanLoss, double Perplexity, int Tokens, int Batches, float Top1Accuracy)
{
    /// <summary>
    /// Perplexity from a mean loss. Perplexity is the exponentiated loss; comparing it to the
    /// vocabulary size says how much better the model is than a uniform guess.
    /// </summary>
    public static double PerplexityFromLoss(float meanLoss) => Math.Exp(meanLoss);
}

/// <summary>
/// Evaluation on held-out text, with no gradient graph. The mean loss uses exactly the same
/// position weighting as <see cref="Trainer.Validate"/>, so a training run's validation number
/// and this evaluation number are comparable; perplexity is its exponential.
/// </summary>
public static class Evaluator
{
    /// <summary>Scores every validation batch of <paramref name="data"/>.</summary>
    public static EvaluationResult Evaluate(Gpt model, DataLoader data)
    {
        ArgumentNullException.ThrowIfNull(data);
        return EvaluateBatches(model, data.ValidationBatches());
    }

    /// <summary>Scores <paramref name="batches"/> in order, weighting each by its position count.</summary>
    public static EvaluationResult EvaluateBatches(Gpt model, IEnumerable<Batch> batches)
    {
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(batches);

        using var _ = GradMode.NoGrad();
        double weightedLoss = 0d;
        var tokens = 0;
        var batchesSeen = 0;
        var correct = 0;
        foreach (var batch in batches)
        {
            if (batch.BatchSize <= 0 || batch.Context <= 0)
            {
                throw new ArgumentException($"Evaluation needs non-empty batches, got batch {batch.BatchSize} × context {batch.Context}.");
            }

            if (batch.Inputs.Length != batch.Positions || batch.Targets.Length != batch.Positions)
            {
                throw new ArgumentException(
                    $"A batch of shape [{batch.BatchSize}, {batch.Context}] needs {batch.Positions} inputs and targets, " +
                    $"got {batch.Inputs.Length} and {batch.Targets.Length}.");
            }

            var logits = model.Forward(batch.Inputs, batch.BatchSize);
            var loss = Functions.CrossEntropyLoss(logits.Reshape(batch.Positions, model.Config.VocabSize), batch.Targets);
            weightedLoss += loss[0] * batch.Positions;
            tokens += batch.Positions;
            batchesSeen++;

            var vocab = model.Config.VocabSize;
            for (var r = 0; r < batch.Positions; r++)
            {
                var start = r * vocab;
                var best = 0;
                for (var v = 1; v < vocab; v++)
                {
                    if (logits.Data[start + v] > logits.Data[start + best])
                    {
                        best = v;
                    }
                }

                if (best == batch.Targets[r])
                {
                    correct++;
                }
            }
        }

        if (batchesSeen == 0)
        {
            throw new ArgumentException("Evaluation needs at least one batch.", nameof(batches));
        }

        var meanLoss = (float)(weightedLoss / tokens);
        return new EvaluationResult(
            meanLoss,
            EvaluationResult.PerplexityFromLoss(meanLoss),
            tokens,
            batchesSeen,
            correct / (float)tokens);
    }
}

/// <summary>
/// One reproducible generation run under one sampling strategy, with simple diversity statistics.
/// </summary>
/// <param name="Name">Display name of the strategy.</param>
/// <param name="Options">The sampling knobs used.</param>
/// <param name="Text">The generated continuation, not including the prompt.</param>
/// <param name="Elapsed">Wall-clock time for the whole run.</param>
/// <param name="TokensPerSecond">Generated characters per second.</param>
/// <param name="DistinctTokens">Number of distinct vocabulary tokens in the continuation.</param>
/// <param name="DistinctBigrams">Number of distinct adjacent token pairs in the continuation.</param>
/// <param name="RepeatedBigramFraction">
/// <c>1 − distinctBigrams / totalBigrams</c>; a crude repetition indicator. 0 for a continuation
/// with fewer than two tokens. Larger is more repetitive, though repetition is not itself an error.
/// </param>
/// <param name="Generation">How the work split between prefill, cached decode and whole-window fallback.</param>
public readonly record struct SamplingRun(
    string Name,
    SamplingOptions Options,
    string Text,
    TimeSpan Elapsed,
    double TokensPerSecond,
    int DistinctTokens,
    int DistinctBigrams,
    double RepeatedBigramFraction,
    GenerationReport Generation);

/// <summary>
/// Runs several sampling strategies from the same prompt and seed and measures their outputs.
/// Each strategy gets the same seed: the generator is deterministic given a model and a seed, so
/// differences come from the strategy rather than from different random streams.
/// </summary>
public static class SamplingComparison
{
    /// <summary>
    /// Generates one continuation per strategy. The prompt is not part of the diversity statistics;
    /// a long common prompt would otherwise dominate the bigram counts.
    /// </summary>
    public static IReadOnlyList<SamplingRun> Run(
        Gpt model,
        Tokenizer tokenizer,
        string prompt,
        int maxTokens,
        int seed,
        IReadOnlyList<(string Name, SamplingOptions Options)> strategies,
        bool useKvCache = true)
    {
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(tokenizer);
        ArgumentNullException.ThrowIfNull(prompt);
        ArgumentNullException.ThrowIfNull(strategies);
        if (maxTokens < 0)
        {
            throw new ArgumentException($"Cannot generate {maxTokens} tokens.", nameof(maxTokens));
        }

        if (strategies.Count == 0)
        {
            throw new ArgumentException("A sampling comparison needs at least one strategy.", nameof(strategies));
        }

        var runs = new List<SamplingRun>(strategies.Count);
        foreach (var (name, options) in strategies)
        {
            if (string.IsNullOrWhiteSpace(name))
            {
                throw new ArgumentException("Every sampling strategy needs a name.", nameof(strategies));
            }

            GenerationReport? report = null;
            var clock = System.Diagnostics.Stopwatch.StartNew();
            var full = Generator.Generate(model, tokenizer, prompt, maxTokens, new Random(seed), options,
                useKvCache: useKvCache, onReport: r => report = r);
            clock.Stop();
            var text = full[prompt.Length..];
            var ids = tokenizer.Encode(text);
            var distinctTokens = ids.Distinct().Count();
            var bigramCount = Math.Max(0, ids.Length - 1);
            var distinctBigrams = 0;
            if (bigramCount > 0)
            {
                var seen = new HashSet<int>();
                for (var i = 0; i < bigramCount; i++)
                {
                    seen.Add(ids[i] * tokenizer.VocabSize + ids[i + 1]);
                }

                distinctBigrams = seen.Count;
            }

            runs.Add(new SamplingRun(
                name,
                options,
                text,
                clock.Elapsed,
                maxTokens / Math.Max(clock.Elapsed.TotalSeconds, 1e-9),
                distinctTokens,
                distinctBigrams,
                bigramCount == 0 ? 0d : 1d - distinctBigrams / (double)bigramCount,
                report!.Value));
        }

        return runs;
    }
}