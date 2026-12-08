using LittleLM.Core;

namespace LittleLM.Tests;

/// <summary>
/// M10's KV cache: prefill is exactly the ordinary causal forward pass, and each decode step is
/// the same model attending to one more cached position. These tests compare the cache against the
/// M8 whole-window path, including the point where absolute-position tables force a fallback.
/// </summary>
public sealed class KvCacheTests
{
    private static Gpt Model(int seed = 1, int context = 8) =>
        new(new GptConfig(VocabSize: 11, ContextLength: context, DModel: 12, NLayers: 2, NHeads: 3, DFeedForward: 24), new Random(seed));

    private static Tokenizer TestTokenizer() => Tokenizer.FromCharacters("abcdefghij\n");

    [Fact]
    public void PrefillAndEveryDecodeMatchTheWholeWindowForward()
    {
        var model = Model();
        int[] prompt = [1, 2, 3, 4, 5];
        var cache = model.NewCache();
        using (GradMode.NoGrad())
        {
            var prefill = model.ForwardCached(prompt, cache);
            Assert.Equal(new[] { 1, 5, 11 }, prefill.Shape.ToArray());
            Assert.Equal(5, cache.Length);

            var expected = model.Forward(prompt, 1);
            AssertClose(expected.Data, prefill.Data);

            for (var step = 0; step < 3; step++)
            {
                var next = step + 6;
                var token = model.ForwardCached(new[] { next }, cache);
                Assert.Equal(new[] { 1, 1, 11 }, token.Shape.ToArray());
                Assert.Equal(6 + step, cache.Length);

                int[] window = [1, 2, 3, 4, 5, 6, 7, 8];
                var full = model.Forward(window[..(6 + step)], 1);
                var last = full.Data.AsSpan(full.Data.Length - model.Config.VocabSize).ToArray();
                AssertClose(last, token.Data);
            }
        }
    }

    [Fact]
    public void CacheCanBeResetAndReusedForAnotherPrompt()
    {
        var model = Model();
        using (GradMode.NoGrad())
        {
            var cache = model.NewCache();
            _ = model.ForwardCached([1, 2, 3], cache);
            Assert.Equal(3, cache.Length);
            cache.Reset();
            Assert.Equal(0, cache.Length);
            Assert.False(cache.IsFull);

            var first = model.ForwardCached([1, 2, 3], cache);
            var second = model.Forward([1, 2, 3], 1);
            AssertClose(second.Data, first.Data);
        }
    }

    [Fact]
    public void CacheRejectsWrongArchitectureWrongCountsAndTrainingMode()
    {
        var model = Model();
        var cache = model.NewCache();
        Assert.Throws<InvalidOperationException>(() => model.ForwardCached([1, 2], cache));

        // The config check alone is not enough: two instances with the same architecture still have
        // different weights, so their keys and values are not interchangeable.
        var sameShape = new Gpt(model.Config, new Random(2));
        Assert.Throws<ArgumentException>(() => sameShape.ForwardCached([1, 2], cache));

        var different = new Gpt(new GptConfig(11, 8, 12, 1, 3, 24), new Random(2));
        Assert.Throws<ArgumentException>(() => different.ForwardCached([1, 2], cache));

        using (GradMode.NoGrad())
        {
            _ = model.ForwardCached([1, 2], cache);
            Assert.Throws<ArgumentException>(() => model.ForwardCached([3, 4], cache));
            Assert.Throws<ArgumentException>(() => model.ForwardCached([], cache));
            Assert.Throws<ArgumentException>(() => model.ForwardCached(new int[model.Config.ContextLength + 1], cache));
        }
    }

    [Fact]
    public void DecodeRefusesToOverflowTheAbsolutePositionTable()
    {
        var model = Model(context: 4);
        var cache = model.NewCache();
        using (GradMode.NoGrad())
        {
            _ = model.ForwardCached([1, 2, 3, 4], cache);
            Assert.True(cache.IsFull);
            Assert.Equal(0, cache.Remaining);
            Assert.Throws<InvalidOperationException>(() => model.ForwardCached([5], cache));
        }
    }

    [Fact]
    public void GenerationWithAndWithoutTheCacheIsIdentical()
    {
        var model = Model(seed: 9, context: 8);
        var tokenizer = TestTokenizer();
        GenerationReport? cachedReport = null;
        GenerationReport? plainReport = null;

        var cached = Generator.Generate(model, tokenizer, "abc", 30, new Random(3), SamplingOptions.Greedy,
            useKvCache: true, onReport: r => cachedReport = r);
        var plain = Generator.Generate(model, tokenizer, "abc", 30, new Random(3), SamplingOptions.Greedy,
            useKvCache: false, onReport: r => plainReport = r);

        Assert.Equal(plain, cached);
        Assert.True(cachedReport is { PrefillTokens: 3, CachedDecodeTokens: > 0 });
        Assert.True(plainReport is { PrefillTokens: 0, CachedDecodeTokens: 0, WholeWindowTokens: 30 });
        Assert.True(cachedReport.Value.WholeWindowTokens > 0, "30 tokens on a context of 8 must exercise the sliding-window fallback");
    }

    [Fact]
    public void GenerationNeedsACharacterToConditionOn()
    {
        var model = Model(context: 8);
        var tokenizer = TestTokenizer();
        Assert.Throws<ArgumentException>(() =>
            Generator.Generate(model, tokenizer, "", 1, new Random(1), SamplingOptions.Greedy));
        Assert.Throws<ArgumentException>(() => Generator.NextTokenDistribution(model, [], SamplingOptions.Greedy));
        Assert.Equal("", Generator.Generate(model, tokenizer, "", 0, new Random(1), SamplingOptions.Greedy));
    }

    [Fact]
    public void GenerationReproducesTheSameTextWithTheSameSeed()
    {
        var model = Model(seed: 4, context: 16);
        var tokenizer = TestTokenizer();
        var options = new SamplingOptions(Temperature: 0.9f, TopK: 5);
        var a = Generator.Generate(model, tokenizer, "abc", 20, new Random(7), options);
        var b = Generator.Generate(model, tokenizer, "abc", 20, new Random(7), options);
        Assert.Equal(a, b);
    }

    [Fact]
    public void GeneratorFallsBackToWholeWindowsAfterTheCacheIsFull()
    {
        var model = Model(seed: 5, context: 4);
        var tokenizer = TestTokenizer();
        GenerationReport? report = null;
        var text = Generator.Generate(model, tokenizer, "abcd", 6, new Random(1), SamplingOptions.Greedy,
            onReport: r => report = r);

        Assert.Equal(10, text.Length);
        Assert.Equal(4, report!.Value.PrefillTokens);
        Assert.Equal(0, report.Value.CachedDecodeTokens);
        Assert.Equal(5, report.Value.WholeWindowTokens);   // prefill predicted token 1; tokens 2–6 each need a full window
    }

    private static void AssertClose(float[] expected, float[] actual, float tolerance = 2e-5f)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (var i = 0; i < expected.Length; i++)
        {
            Assert.True(MathF.Abs(expected[i] - actual[i]) <= tolerance,
                $"index {i}: expected {expected[i]:R}, got {actual[i]:R} (difference {MathF.Abs(expected[i] - actual[i]):R})");
        }
    }
}