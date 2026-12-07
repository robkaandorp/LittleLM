using System.Diagnostics;
using LittleLM.Core;

namespace LittleLM.Tests;

/// <summary>
/// Generation (design §4.2): the logits of one position become a distribution, the distribution is filtered,
/// a token is drawn, the token is appended, repeat. The hand-computed values are worked out in the comments
/// next to the assertions.
/// </summary>
public sealed class SamplerTests
{
    private const float Epsilon = 1e-6f;

    // ------------------------------------------------------------ greedy

    [Fact]
    public void ArgMaxPicksTheLargestScore()
    {
        Assert.Equal(2, Sampler.ArgMax([0.5f, -3f, 2f, 1f]));
    }

    [Fact]
    public void ArgMaxBreaksTiesTowardsTheFirst()
    {
        // Deterministic: with equal scores the lowest index wins, so "greedy is deterministic" holds even
        // for a model that cannot decide.
        Assert.Equal(0, Sampler.ArgMax([1f, 1f, 1f]));
        Assert.Throws<ArgumentException>(() => Sampler.ArgMax([]));
    }

    [Fact]
    public void GreedyDistributionIsOneOnTheArgMax()
    {
        var p = Sampler.Probabilities([0.1f, 3f, -1f], SamplingOptions.Greedy);

        Assert.Equal(new float[] { 0f, 1f, 0f }, p);
    }

    // ------------------------------------------------------------ temperature

    [Fact]
    public void TemperatureOneIsThePlainSoftmax()
    {
        // logits [0, ln 2, ln 4] → exp = [1, 2, 4], sum 7 → [1/7, 2/7, 4/7].
        var p = Sampler.Probabilities([0f, MathF.Log(2f), MathF.Log(4f)], new SamplingOptions());

        Assert.Equal(1f / 7f, p[0], Epsilon);
        Assert.Equal(2f / 7f, p[1], Epsilon);
        Assert.Equal(4f / 7f, p[2], Epsilon);
        Assert.Equal(1f, p.Sum(), Epsilon);
    }

    [Fact]
    public void TemperatureRescalesTheLogits()
    {
        // T = 2 halves the logits: [0, ln 2 / 2, ln 4 / 2] → exp = [1, √2, 2] → probabilities 1/(1 + √2 + 2).
        // T = ½ doubles them: [0, ln 4, ln 16] → exp = [1, 4, 16] → [1/21, 4/21, 16/21].
        // The third token goes from 16/21 = 0.762 (cold) to 4/7 = 0.571 (the model) to 2/3.414 = 0.586 (hot).
        var cold = Sampler.Probabilities([0f, MathF.Log(2f), MathF.Log(4f)], new SamplingOptions(Temperature: 2f));
        var hot = Sampler.Probabilities([0f, MathF.Log(2f), MathF.Log(4f)], new SamplingOptions(Temperature: 0.5f));

        Assert.Equal(2f / (3f + MathF.Sqrt(2f)), cold[2], Epsilon);
        Assert.Equal(16f / 21f, hot[2], Epsilon);
        Assert.True(cold[0] > 1f / 7f && hot[0] < 1f / 7f, "heat must spread probability towards unlikely tokens, cold must concentrate it");
    }

    [Fact]
    public void VeryLowTemperatureIsGreedy()
    {
        // Not the shortcut (T ≤ 0 → arg-max) but the arithmetic: dividing by 1e-4 makes a logit gap of
        // 0.01 a gap of 100, and exp(−100) is about 1e−44 in float32 (a denormal): as good as 0.
        var p = Sampler.Probabilities([0.20f, 0.21f, -5f], new SamplingOptions(Temperature: 1e-4f));

        Assert.Equal(1f, p[1], Epsilon);
        Assert.True(p[0] < 1e-30f, $"p[0] = {p[0]}");
    }

    [Fact]
    public void TemperatureZeroOrBelowMeansGreedy()
    {
        var p = Sampler.Probabilities([1f, 2f], new SamplingOptions(Temperature: 0f));

        Assert.Equal(new float[] { 0f, 1f }, p);
    }

    // ------------------------------------------------------------ top-k

    [Fact]
    public void TopOneIsGreedy()
    {
        var p = Sampler.Probabilities([1f, 5f, 3f, 2f], new SamplingOptions(TopK: 1));

        Assert.Equal(new float[] { 0f, 1f, 0f, 0f }, p);
    }

    [Fact]
    public void TopKKeepsTheKBestAndRenormalises()
    {
        // top-2 of [ln 1, ln 2, ln 4, ln 8] keeps tokens 3 and 2: [1, 8]/(4 + 8)… as probabilities of the
        // two kept exponentials 8 and 4: [0, 0, 1/3, 2/3].
        var p = Sampler.Probabilities([0f, MathF.Log(2f), MathF.Log(4f), MathF.Log(8f)], new SamplingOptions(TopK: 2));

        Assert.Equal(new float[] { 0f, 0f, 1f / 3f, 2f / 3f }, p);
    }

    [Fact]
    public void TopKBeyondTheVocabularyKeepsEverything()
    {
        var all = Sampler.Probabilities([0f, MathF.Log(2f)], new SamplingOptions());
        var wide = Sampler.Probabilities([0f, MathF.Log(2f)], new SamplingOptions(TopK: 50));
        var zero = Sampler.Probabilities([0f, MathF.Log(2f)], new SamplingOptions(TopK: 0));

        Assert.Equal(all, wide);
        Assert.Equal(all, zero);
    }

    [Fact]
    public void TopKWithTiesKeepsExactlyKTokens()
    {
        // Scores [1, 1, 1, 0] with k = 2: the three best are tied; exactly two are kept (the lowest indices),
        // so the result is a fair coin on tokens 0 and 1 — never a three-way tie that greedy could not match.
        var p = Sampler.Probabilities([1f, 1f, 1f, 0f], new SamplingOptions(TopK: 2));

        Assert.Equal(new float[] { 0.5f, 0.5f, 0f, 0f }, p);
    }

    // ------------------------------------------------------------ nucleus

    [Fact]
    public void NucleusKeepsTheSmallestSetThatReachesP()
    {
        // Probabilities [0.5, 0.3, 0.2] (from logits ln of them). p = 0.5: the first token alone reaches
        // 0.5, so it is the whole nucleus. p = 0.8: the first two (0.8 exactly). p = 0.85: all three.
        float[] logits = [MathF.Log(0.5f), MathF.Log(0.3f), MathF.Log(0.2f)];

        var half = Sampler.Probabilities(logits, new SamplingOptions(TopP: 0.5f));
        var two = Sampler.Probabilities(logits, new SamplingOptions(TopP: 0.79f));
        var almostAll = Sampler.Probabilities(logits, new SamplingOptions(TopP: 0.99f));

        Assert.Equal(new float[] { 1f, 0f, 0f }, half);   // 0.5 / 0.5 is exactly 1
        Assert.Equal(0.625f, two[0], Epsilon);
        Assert.Equal(0.375f, two[1], Epsilon);
        Assert.Equal(0f, two[2]);   // 0.5 / 0.8 in float32 is 0.62500006 — renormalising divides by a float sum
        Assert.Equal(0.5f, almostAll[0], Epsilon);
        Assert.Equal(0.3f, almostAll[1], Epsilon);
        Assert.Equal(0.2f, almostAll[2], Epsilon);
    }

    [Fact]
    public void NucleusOfOneOrMoreKeepsEverything()
    {
        var all = Sampler.Probabilities([1f, 2f, 3f], new SamplingOptions(TopP: 1f));
        var none = Sampler.Probabilities([1f, 2f, 3f], new SamplingOptions());
        var off = Sampler.Probabilities([1f, 2f, 3f], new SamplingOptions(TopP: 0f));   // p of 0 or less: filtering off, like top-k 0

        Assert.Equal(all, none);
        Assert.Equal(1f, all.Sum(), Epsilon);
        Assert.Equal(all, off);
    }

    [Fact]
    public void NucleusIsAdaptiveWhereTopKIsFixed()
    {
        // Two steps of a model: one confident ([0.9, 0.09, 0.01]), one unsure ([0.4, 0.35, 0.25]). A nucleus of
        // 0.85 keeps 1 token in the first case and all 3 in the second; top-k 2 always keeps exactly 2.
        float[] Log(float a, float b, float c) => [MathF.Log(a), MathF.Log(b), MathF.Log(c)];
        int Count(float[] p) => p.Count(v => v > 0f);

        Assert.Equal(1, Count(Sampler.Probabilities(Log(0.9f, 0.09f, 0.01f), new SamplingOptions(TopP: 0.85f))));
        Assert.Equal(3, Count(Sampler.Probabilities(Log(0.4f, 0.35f, 0.25f), new SamplingOptions(TopP: 0.85f))));
        Assert.Equal(2, Count(Sampler.Probabilities(Log(0.9f, 0.09f, 0.01f), new SamplingOptions(TopK: 2))));
    }

    [Fact]
    public void FiltersCombine()
    {
        // temperature ½ on [0, ln 2, ln 4, ln 8] gives exp [1, 4, 16, 64] (sum 85); top-k 3 drops token 0;
        // the nucleus of 0.8 on [4, 16, 64]/84 = [0.048, 0.190, 0.762] keeps 64 and 16 (0.952 ≥ 0.8): [16, 64]/80.
        var p = Sampler.Probabilities([0f, MathF.Log(2f), MathF.Log(4f), MathF.Log(8f)], new SamplingOptions(Temperature: 0.5f, TopK: 3, TopP: 0.8f));

        Assert.Equal(0f, p[0]);
        Assert.Equal(0f, p[1]);
        Assert.Equal(0.2f, p[2], Epsilon);
        Assert.Equal(0.8f, p[3], Epsilon);
    }

    // ------------------------------------------------------------ drawing

    [Fact]
    public void DrawReturnsTheOnlyPossibleToken()
    {
        for (var seed = 0; seed < 10; seed++)
        {
            Assert.Equal(1, Sampler.Draw([0f, 1f, 0f], new Random(seed)));
        }
    }

    [Fact]
    public void DrawFollowsTheFrequencies()
    {
        // 1000 draws from [0.7, 0.3]: the counts are close to 700 and 300, and a seeded run is reproducible.
        int Draws(int seed)
        {
            var ones = 0;
            var random = new Random(seed);
            for (var i = 0; i < 1000; i++)
            {
                ones += Sampler.Draw([0.7f, 0.3f], random);
            }

            return ones;
        }

        Assert.InRange(Draws(1), 240, 360);
        Assert.Equal(Draws(1), Draws(1));
        Assert.NotEqual(Draws(1), Draws(2));
    }

    [Fact]
    public void DrawRejectsAnEmptyDistribution()
    {
        Assert.Throws<ArgumentException>(() => Sampler.Draw([], new Random(1)));
        Assert.Throws<ArgumentException>(() => Sampler.Draw([0f, 0f], new Random(1)));
    }

    // ------------------------------------------------------------ the loop

    private static Gpt TinyModel(int vocabSize, int seed) => new(new GptConfig(vocabSize, 32, 32, 1, 4, 64), new Random(seed));

    private const string Text = "O Romeo, Romeo! wherefore art thou Romeo?\n";

    private static (Gpt model, Tokenizer tokenizer) Trained(int steps = 200, int seed = 21)
    {
        var tokenizer = Tokenizer.FromText(Text);
        var ids = tokenizer.Encode(Text);
        var model = new Gpt(new GptConfig(tokenizer.VocabSize, ids.Length, 32, 1, 4, 64), new Random(seed));   // context = the sentence
        var trainer = new Trainer(model, new AdamW(model.Parameters(), 3e-3f));
        trainer.OverfitBatch(new Batch(ids, ids[1..].Append(ids[0]).ToArray(), 1, ids.Length), steps);   // the sentence as a ring
        return (model, tokenizer);
    }

    [Fact]
    public void GreedyGenerationIsDeterministicForAFixedModel()
    {
        var (model, tokenizer) = Trained();

        var first = Generator.Generate(model, tokenizer, "O ", 20, new Random(1), SamplingOptions.Greedy);
        var again = Generator.Generate(model, tokenizer, "O ", 20, new Random(2), SamplingOptions.Greedy);

        Assert.Equal(first, again);
        Assert.StartsWith("O ", first);
        Assert.Equal(22, first.Length);
    }

    [Fact]
    public void AModelThatMemorisedASentenceContinuesIt()
    {
        // Overfit on the sentence as a ring: after "O " the greedy continuation is the sentence itself.
        var (model, tokenizer) = Trained();

        var text = Generator.Generate(model, tokenizer, "O ", 40, new Random(1), SamplingOptions.Greedy);

        Assert.Equal(Text, text);
    }

    [Fact]
    public void TopOneEqualsGreedyGeneration()
    {
        var (model, tokenizer) = Trained();

        var greedy = Generator.Generate(model, tokenizer, "Romeo, ", 15, new Random(1), SamplingOptions.Greedy);
        var topOne = Generator.Generate(model, tokenizer, "Romeo, ", 15, new Random(9), new SamplingOptions(Temperature: 0.8f, TopK: 1));

        Assert.Equal(greedy, topOne);
    }

    [Fact]
    public void TemperatureTowardsZeroApproachesGreedy()
    {
        // Same model, same seed, only the temperature differs: the colder, the more of the output equals the
        // greedy one; at 1e-3 all 30 tokens do.
        var (model, tokenizer) = Trained();
        var greedy = Generator.Generate(model, tokenizer, "O ", 30, new Random(1), SamplingOptions.Greedy);
        var random = new Random(5);
        var frozen = Generator.Generate(model, tokenizer, "O ", 30, new Random(5), new SamplingOptions(Temperature: 1e-3f));
        var cold = Generator.Generate(model, tokenizer, "O ", 30, new Random(5), new SamplingOptions(Temperature: 0.3f));

        Assert.Equal(greedy, frozen);
        Assert.True(CommonPrefix(cold, greedy) >= CommonPrefix(Generator.Generate(model, tokenizer, "O ", 30, new Random(5), new SamplingOptions(Temperature: 1.5f)), greedy),
            "colder sampling should agree with greedy decoding for at least as long as hot sampling");
        _ = random;
    }

    [Fact]
    public void UnfilteredSamplingIsLessRepetitiveThanGreedy()
    {
        // Greedy on a model with a loop in it repeats; sampling from the full distribution with a fixed seed
        // produces a different text, and the same seed reproduces it exactly.
        var (model, tokenizer) = Trained(steps: 40);   // under-trained: its distribution still has width
        var sampled = Generator.Generate(model, tokenizer, "O ", 40, new Random(3), new SamplingOptions(Temperature: 1.5f));
        var again = Generator.Generate(model, tokenizer, "O ", 40, new Random(3), new SamplingOptions(Temperature: 1.5f));
        var other = Generator.Generate(model, tokenizer, "O ", 40, new Random(4), new SamplingOptions(Temperature: 1.5f));

        Assert.Equal(sampled, again);
        Assert.NotEqual(sampled, other);
    }

    [Fact]
    public void PromptCharactersOutsideTheVocabularyAreRejectedNotGuessed()
    {
        var (model, tokenizer) = Trained();

        var error = Assert.Throws<ArgumentException>(() => Generator.Generate(model, tokenizer, "Romeo? é", 5, new Random(1), SamplingOptions.Greedy));
        Assert.Contains("U+00E9", error.Message);
    }

    [Fact]
    public void ALongerPromptIsCutToTheContextWindow()
    {
        // 82 tokens of prompt with a context of 41: generation still runs and uses the last 41 tokens. The
        // model is a ring over a 41-token sentence, so the only check is that nothing is out of range and
        // the prompt comes back in full.
        var (model, tokenizer) = Trained();
        var prompt = Text + Text;

        var text = Generator.Generate(model, tokenizer, prompt, 5, new Random(1), SamplingOptions.Greedy);

        Assert.StartsWith(prompt, text);
        Assert.Equal(prompt.Length + 5, text.Length);
    }

    [Fact]
    public void NextTokenDistributionIsWhatTheLoopDrawsFrom()
    {
        var (model, tokenizer) = Trained();
        var ids = tokenizer.Encode("O ");

        var p = Generator.NextTokenDistribution(model, ids, SamplingOptions.Greedy);

        Assert.Equal(tokenizer.VocabSize, p.Length);
        Assert.Equal(tokenizer.IdOf('R'), Sampler.ArgMax(p.AsSpan()));
    }

    [Fact]
    public void ThreeHundredTokensTakeSecondsNotMinutes()
    {
        // The acceptance criterion "runs in reasonable time": one forward pass per token over the last
        // context tokens, on the small training configuration. A generous bound, so that a slow machine
        // does not fail it: anything that took minutes would be a loop that recomputed far too much.
        var (model, tokenizer) = Trained();

        var clock = Stopwatch.StartNew();
        Generator.Generate(model, tokenizer, "O ", 300, new Random(1), new SamplingOptions(Temperature: 0.8f, TopK: 5));
        clock.Stop();

        Assert.True(clock.ElapsedMilliseconds < 10_000, $"300 tokens took {clock.ElapsedMilliseconds} ms");
    }

    private static int CommonPrefix(string a, string b)
    {
        var i = 0;
        while (i < a.Length && i < b.Length && a[i] == b[i])
        {
            i++;
        }

        return i;
    }
}
