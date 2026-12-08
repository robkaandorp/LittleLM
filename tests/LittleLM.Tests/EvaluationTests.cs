using LittleLM.Core;

namespace LittleLM.Tests;

/// <summary>
/// M10's evaluation: the held-out loss of training must be the same number the evaluator computes,
/// perplexity is its exponential, and sampling comparisons must be reproducible.
/// </summary>
public sealed class EvaluationTests
{
    private static Gpt Model(int seed = 1) =>
        new(new GptConfig(VocabSize: 7, ContextLength: 6, DModel: 12, NLayers: 1, NHeads: 3, DFeedForward: 24), new Random(seed));

    private static Tokenizer TestTokenizer() => Tokenizer.FromCharacters("abcdefg");

    [Fact]
    public void EvaluationAgreesWithTheTrainersHeldOutLoss()
    {
        var tokenizer = TestTokenizer();
        var text = "abcdabcdabcdabcdabcdabcdabcdabcdabcdabcdabcdabcdabcdabcdabcdabcd";
        var ids = tokenizer.Encode(text);
        var loader = new DataLoader(ids, context: 6, batchSize: 4, new Random(1));
        var model = Model();
        var trainer = new Trainer(model, new AdamW(model.Parameters(), 1e-3f));
        var validation = trainer.Validate(loader);

        var result = Evaluator.Evaluate(model, loader);

        Assert.Equal(validation, result.MeanLoss, 1e-6f);
        Assert.Equal(Math.Exp(validation), result.Perplexity, 1e-5);
        Assert.True(result.Tokens > 0);
        Assert.True(result.Batches > 0);
        Assert.InRange(result.Top1Accuracy, 0f, 1f);
    }

    [Fact]
    public void PerfectPredictionsHavePerplexityOneAndFullAccuracy()
    {
        var model = Model();
        // A bias of 1000 on token 0 and a zero head weight make every prediction a near-certain 0,
        // whatever the residual stream contains.
        Array.Clear(model.Head.Weight.Data);
        Array.Clear(model.Head.Bias.Data);
        model.Head.Bias.Data[0] = 1000f;
        var batch = new Batch(new int[12], new int[12], 2, 6);

        var result = Evaluator.EvaluateBatches(model, [batch]);

        Assert.Equal(1d, result.Perplexity, 1e-6);
        Assert.Equal(1f, result.Top1Accuracy);
        Assert.True(result.MeanLoss < 1e-6f);
    }

    [Fact]
    public void EvaluationRejectsMalformedOrEmptyBatches()
    {
        var model = Model();
        Assert.Throws<ArgumentException>(() => Evaluator.EvaluateBatches(model, []));
        Assert.Throws<ArgumentException>(() => Evaluator.EvaluateBatches(model, [new Batch([1, 2], [1], 1, 2)]));
    }

    [Fact]
    public void SamplingComparisonUsesTheSameSeedAndReportsDiversity()
    {
        var tokenizer = TestTokenizer();
        var model = new Gpt(new GptConfig(tokenizer.VocabSize, 8, 12, 1, 3, 24), new Random(3));
        var strategies = new (string, SamplingOptions)[]
        {
            ("greedy", SamplingOptions.Greedy),
            ("warm", new SamplingOptions(Temperature: 1.2f)),
            ("top-2", new SamplingOptions(Temperature: 0.8f, TopK: 2)),
        };

        var first = SamplingComparison.Run(model, tokenizer, "abc", 30, seed: 7, strategies);
        var second = SamplingComparison.Run(model, tokenizer, "abc", 30, seed: 7, strategies);

        Assert.Equal(3, first.Count);
        for (var i = 0; i < first.Count; i++)
        {
            Assert.Equal(first[i].Text, second[i].Text);
            Assert.Equal(30, first[i].Text.Length);
            Assert.Equal(strategies[i].Item1, first[i].Name);
            Assert.InRange(first[i].DistinctTokens, 1, tokenizer.VocabSize);
            Assert.InRange(first[i].DistinctBigrams, 0, 29);
            Assert.InRange(first[i].RepeatedBigramFraction, 0d, 1d);
            Assert.True(first[i].Generation.UsedKvCache);
        }
    }

    [Fact]
    public void UncachedAndCachedSamplingComparisonsAreTheSameText()
    {
        var tokenizer = TestTokenizer();
        var model = new Gpt(new GptConfig(tokenizer.VocabSize, 8, 12, 1, 3, 24), new Random(4));
        var strategies = new (string, SamplingOptions)[]
        {
            ("temperature", new SamplingOptions(Temperature: 0.9f)),
            ("nucleus", new SamplingOptions(Temperature: 0.9f, TopP: 0.8f)),
        };

        var cached = SamplingComparison.Run(model, tokenizer, "abc", 20, 5, strategies, useKvCache: true);
        var plain = SamplingComparison.Run(model, tokenizer, "abc", 20, 5, strategies, useKvCache: false);

        Assert.Equal(cached[0].Text, plain[0].Text);
        Assert.Equal(cached[1].Text, plain[1].Text);
    }
}