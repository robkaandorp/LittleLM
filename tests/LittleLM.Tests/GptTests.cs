using LittleLM.Core;

namespace LittleLM.Tests;

/// <summary>
/// From layers to a model: layer norm, the Transformer block, the GPT assembly, its parameter arithmetic
/// and the two behaviours the block exists for — a shortcut that keeps depth trainable, and a model that
/// overfits a sentence.
/// </summary>
public sealed class GptTests
{
    private const float Epsilon = 1e-5f;

    // ------------------------------------------------------------ layer norm as a layer

    [Fact]
    public void LayerNormStartsAsStandardisation()
    {
        var norm = new LayerNorm(8);
        var x = GradientCheck.Random([3, 8], 1, 3f) + 5f;   // far from zero mean and unit spread

        var y = norm.Forward(x);

        Assert.Equal(16, norm.ParameterCount());
        for (var r = 0; r < 3; r++)
        {
            var mean = 0f;
            for (var j = 0; j < 8; j++)
            {
                mean += y[r, j];
            }

            mean /= 8f;
            var variance = 0f;
            for (var j = 0; j < 8; j++)
            {
                variance += (y[r, j] - mean) * (y[r, j] - mean);
            }

            Assert.Equal(0f, mean, Epsilon);
            Assert.Equal(1f, variance / 8f, Epsilon);
        }
    }

    [Fact]
    public void LayerNormLearnsAScaleAndAShiftPerFeature()
    {
        // gamma = 2, beta = [10, 0, 0, 0]. Row [1, −1, 1, −1] has mean 0 and variance 1, so it is already
        // "normalised": y = 2·x + beta = [2 + 10, −2 + 0, 2 + 0, −2 + 0] = [12, −2, 2, −2].
        // (The author's first attempt wrote 10 into every position — only the first feature is shifted.)
        var norm = new LayerNorm(4);
        new float[] { 2f, 2f, 2f, 2f }.CopyTo(norm.Gamma.Data);
        new float[] { 10f, 0f, 0f, 0f }.CopyTo(norm.Beta.Data);
        var x = Tensor.FromRows([1f, -1f, 1f, -1f], [1f, -1f, 1f, -1f]);

        var y = norm.Forward(x);

        // 1e-5 inside the square root makes the standard deviation √(1 + 1e-5), so each value is 1e-5 below
        // the exact one: a property of the epsilon, not rounding noise.
        var expected = new float[] { 12f, -2f, 2f, -2f, 12f, -2f, 2f, -2f };
        for (var i = 0; i < expected.Length; i++)
        {
            Assert.Equal(expected[i], y.Data[i], 1e-4f);
        }
    }

    [Fact]
    public void LayerNormGradientCheckForEveryParameter() =>
        GradientCheck.Check(new LayerNorm(6), GradientCheck.Random([2, 3, 6], 2, 2f));

    [Fact]
    public void LayerNormRejectsOtherWidths()
    {
        Assert.Throws<ShapeException>(() => new LayerNorm(4).Forward(new Tensor(2, 5)));
        Assert.Throws<ArgumentException>(() => new LayerNorm(0));
    }

    // ------------------------------------------------------------ the block: a shortcut with two additions

    [Fact]
    public void BlockIsThePreNormFormula()
    {
        // y = x + Attention(LN1(x));  z = y + MLP(LN2(y)) — composed here from the block's own sub-layers.
        var block = new TransformerBlock(new GptConfig(5, 4, 4, 1, 2), new Random(3));
        var x = GradientCheck.Random([2, 4, 4], 4);

        var y = x + block.Attention.Forward(block.Norm1.Forward(x));
        var expected = y + block.FeedForward.Forward(block.Norm2.Forward(y));

        Assert.Equal(expected.Data, block.Forward(x).Data);
    }

    [Fact]
    public void BlockWithSilentSubLayersIsTheIdentity()
    {
        // With both residual projections zeroed the sub-layers add nothing: the block is its shortcut.
        // That is what a fresh block approximates, and why a deep stack starts out trainable.
        var block = new TransformerBlock(new GptConfig(5, 4, 4, 2, 2), new Random(5));
        foreach (var linear in new[] { block.Attention.OutputProjection, block.FeedForward.Output })
        {
            Array.Clear(linear.Weight.Data);
            Array.Clear(linear.Bias.Data);
        }

        var x = GradientCheck.Random([2, 4, 4], 6);

        Assert.Equal(x.Data, block.Forward(x).Data);
    }

    [Fact]
    public void FreshBlocksChangeTheStreamOnlyALittle()
    {
        // GPT-2 initialisation: residual projections scaled by 1/√(2·n_layers). Four blocks in, the stream is
        // still mostly the embedding the tokens came in as — the blocks refine it rather than replace it.
        var config = new GptConfig(5, 8, 16, 4, 2);
        var model = new Gpt(config, new Random(7));
        int[] ids = [1, 2, 3, 4, 0, 1, 2, 3];
        var embedding = model.Tokens.Forward(ids, 1, 8) + model.Positions.Forward(8, 1);
        var through = embedding;
        Tensor output;
        using (GradMode.NoGrad())
        {
            foreach (var block in model.Blocks)
            {
                through = block.Forward(through);
            }

            output = through;
        }

        var before = embedding.Data.Sum(v => v * v);
        var change = 0f;
        for (var i = 0; i < output.Length; i++)
        {
            change += (output.Data[i] - embedding.Data[i]) * (output.Data[i] - embedding.Data[i]);
        }

        Assert.True(change < 0.25f * before, $"the blocks changed {change / before:P0} of the stream's energy");
    }

    [Fact]
    public void BlockGradientCheckForEveryParameterAndTheInput() =>
        GradientCheck.Check(new TransformerBlock(new GptConfig(5, 4, 4, 1, 2, 8), new Random(8)), GradientCheck.Random([1, 3, 4], 9));

    // ------------------------------------------------------------ parameter arithmetic (design §3.3)

    [Fact]
    public void ReferenceConfigurationHasTheHandComputedParameterCount()
    {
        // Per block, d_model 128, d_ff 512:
        //   attention: 4 projections of [128, 128] plus 4 biases of 128      = 4·(16,384 + 128)  =  66,048
        //   mlp:       [128, 512] + 512 and [512, 128] + 128                  = 65,600 + 66,112  = 131,712
        //   layer norms: 2 × (128 + 128)                                                           =     512
        //   block total                                                                              = 198,272
        // Around the blocks: tokens 65·128 = 8,320; positions 128·128 = 16,384; final norm 256; head 128·65 + 65 = 8,385.
        // 4 × 198,272 + 8,320 + 16,384 + 256 + 8,385 = 826,433.
        var config = GptConfig.Reference();
        var model = new Gpt(config, new Random(10));

        Assert.Equal(198_272, model.Blocks[0].ParameterCount());
        Assert.Equal(66_048, model.Blocks[0].Attention.ParameterCount());
        Assert.Equal(131_712, model.Blocks[0].FeedForward.ParameterCount());
        Assert.Equal(8_320, model.Tokens.ParameterCount());
        Assert.Equal(16_384, model.Positions.ParameterCount());
        Assert.Equal(8_385, model.Head.ParameterCount());
        Assert.Equal(826_433, model.ParameterCount());
        Assert.Equal(826_433, config.ExpectedParameterCount());
    }

    [Fact]
    public void ParameterFormulaMatchesAModelBuiltByHand()
    {
        // vocab 6, context 4, d_model 8, 1 layer, 2 heads, d_ff 16:
        //   attention 4·(64 + 8) = 288; mlp (8·16 + 16) + (16·8 + 8) = 280; norms 32  → block 600
        //   tokens 48, positions 32, final norm 16, head 54                  → total 750
        var model = new Gpt(new GptConfig(6, 4, 8, 1, 2, 16), new Random(11));

        Assert.Equal(600, model.Blocks[0].ParameterCount());
        Assert.Equal(750, model.ParameterCount());
        Assert.Equal(750, model.Config.ExpectedParameterCount());
    }

    [Fact]
    public void InvalidConfigurationsAreRejected()
    {
        Assert.Throws<ArgumentException>(() => new Gpt(new GptConfig(5, 4, 8, 1, 3), new Random(12)));   // heads do not divide the width
        Assert.Throws<ArgumentException>(() => new Gpt(new GptConfig(5, 4, 8, 0, 2), new Random(12)));   // no layers
        Assert.Throws<ArgumentException>(() => new Gpt(new GptConfig(5, 1, 8, 1, 2), new Random(12)));   // a context of one token has nothing to predict
    }

    // ------------------------------------------------------------ the model

    [Fact]
    public void ForwardProducesLogitsForEveryPositionAndToken()
    {
        var model = new Gpt(new GptConfig(7, 6, 8, 2, 2), new Random(13));
        int[] ids = [1, 2, 3, 4, 5, 6, 0, 1, 2, 3];

        var logits = model.Forward(ids, 2);

        Assert.Equal(new[] { 2, 5, 7 }, logits.Shape.ToArray());
        Assert.All(logits.Data, v => Assert.True(float.IsFinite(v)));
    }

    [Fact]
    public void ForwardRejectsMisshapenOrTooLongInput()
    {
        var model = new Gpt(new GptConfig(7, 4, 8, 1, 2), new Random(14));

        Assert.Throws<ShapeException>(() => model.Forward([1, 2, 3], 2));        // not a whole number of rows
        Assert.Throws<ShapeException>(() => model.Forward([1, 2, 3, 4, 5], 1));   // longer than the context
    }

    [Fact]
    public void UntrainedModelIsNearlyUniformAndANextTokenLossOfLogVocab()
    {
        // With small random weights every logit is near zero, so every token is about equally likely.
        var model = new Gpt(new GptConfig(17, 6, 8, 2, 2), new Random(15));
        int[] ids = [0, 5, 16, 3, 3, 9];

        var logits = model.Forward(ids, 1);
        var loss = model.NextTokenLoss(ids, 1);

        Assert.Equal(MathF.Log(17f), loss[0], 0.05f);
        var mean = logits.Sum()[0] / logits.Length;
        var std = MathF.Sqrt(((logits * logits).Sum()[0] / logits.Length) - mean * mean);
        Assert.True(std < 0.15f, $"logit standard deviation {std:F3}");
    }

    [Fact]
    public void GradientReachesEveryParameterOfEveryLayer()
    {
        var model = new Gpt(new GptConfig(6, 5, 8, 3, 2), new Random(16));
        int[] ids = [1, 2, 3, 4, 5, 0, 1, 2, 3, 4];

        var loss = model.NextTokenLoss(ids, 2);
        loss.Backward();

        Assert.Equal(model.ParameterCount(), model.Parameters().Sum(p => p.Length));
        foreach (var p in model.Parameters())
        {
            Assert.NotNull(p.Grad);
            Assert.All(p.Grad.Data, g => Assert.True(float.IsFinite(g)));
            Assert.Contains(p.Grad.Data, g => g != 0f);
        }
    }

    [Fact]
    public void WholeModelGradientCheck()
    {
        // Every parameter of a one-block model against central differences, through embeddings, attention,
        // both norms, the MLP, the final norm and the head: 237 scalars, the chain rule over the whole graph.
        // Tolerance 4e-3 instead of the default 2e-3: the default step h = 1e-2 is half the size of these
        // 0.02-scale weights, and the truncation error that causes grows through a seven-deep composition.
        // A wrong derivative is still off by orders of magnitude more than this.
        var model = new Gpt(new GptConfig(5, 3, 4, 1, 1, 8), new Random(17));
        int[] ids = [1, 4, 0];

        Assert.Equal(237, model.ParameterCount());
        GradientCheck.Check(4e-3f, () => model.NextTokenLoss(ids, 1), model.Parameters().ToArray());
    }

    [Fact]
    public void TheFutureCannotLeakIntoEarlierLogits()
    {
        // The same prefix must give the same logits at its positions, whatever comes after it.
        var model = new Gpt(new GptConfig(7, 8, 8, 2, 2), new Random(18));
        int[] prefix = [1, 2, 3, 4];

        Tensor first;
        Tensor extended;
        using (GradMode.NoGrad())
        {
            first = model.Forward(prefix, 1);
            extended = model.Forward([1, 2, 3, 4, 6, 0, 5, 3], 1);
        }

        Assert.Equal(first.Data.AsSpan(0, first.Length).ToArray(), extended.Data.AsSpan(0, first.Length).ToArray());
        for (var i = 0; i < first.Length; i++)
        {
            Assert.Equal(first.Data[i], extended.Data[i], Epsilon);
        }
    }

    [Fact]
    public void AOneLayerModelOverfitsASentence()
    {
        // "To be, or not to be, that is the question" over 17 symbols: the next-token loss starts at
        // ln 17 ≈ 2.83 and, with plain SGD, is below 0.05 after 300 steps on this one sentence.
        const string sentence = "O Romeo, Romeo! wherefore art thou Romeo?\n";
        var tokenizer = Tokenizer.FromText(sentence);
        var ids = tokenizer.Encode(sentence);
        var model = new Gpt(new GptConfig(tokenizer.VocabSize, ids.Length, 16, 1, 2), new Random(19));
        var optimizer = new Sgd(model.Parameters(), 0.3f);

        var initial = model.NextTokenLoss(ids, 1)[0];
        for (var step = 0; step < 300; step++)
        {
            foreach (var p in model.Parameters())
            {
                p.ZeroGrad();
            }

            var loss = model.NextTokenLoss(ids, 1);
            loss.Backward();
            optimizer.Step();
        }

        var final = model.NextTokenLoss(ids, 1)[0];

        Assert.Equal(MathF.Log(17f), initial, 0.1f);
        Assert.True(final < 0.05f, $"loss {final:F4}");

        // And the greedy prediction is the sentence itself, shifted by one token.
        var logits = model.ForwardNoGrad(ids, 1);
        var predicted = new int[ids.Length];
        for (var t = 0; t < ids.Length; t++)
        {
            var best = 0;
            for (var c = 1; c < tokenizer.VocabSize; c++)
            {
                if (logits[0, t, c] > logits[0, t, best])
                {
                    best = c;
                }
            }

            predicted[t] = best;
        }

        Assert.Equal(ids[1..], predicted[..^1]);
    }

    [Fact]
    public void AThreeLayerModelTrainsJustAsEasily()
    {
        // Depth costs nothing here because of the shortcuts: three blocks overfit the same sentence as
        // quickly as one. Stacking blocks without the residual additions would not.
        const string sentence = "O Romeo, Romeo! wherefore art thou Romeo?\n";
        var tokenizer = Tokenizer.FromText(sentence);
        var ids = tokenizer.Encode(sentence);
        var model = new Gpt(new GptConfig(tokenizer.VocabSize, ids.Length, 16, 3, 2), new Random(20));
        var optimizer = new Sgd(model.Parameters(), 0.3f);

        for (var step = 0; step < 300; step++)
        {
            foreach (var p in model.Parameters())
            {
                p.ZeroGrad();
            }

            var loss = model.NextTokenLoss(ids, 1);
            loss.Backward();
            optimizer.Step();
        }

        Assert.True(model.NextTokenLoss(ids, 1)[0] < 0.05f);
    }

    [Fact]
    public void DescribeReportsTheStructureAndTheMatchingFormula()
    {
        var description = new Gpt(new GptConfig(6, 4, 8, 1, 2, 16), new Random(21)).Describe();

        Assert.Contains("vocab 6, context 4, d_model 8, 1 layers, 2 heads, d_ff 16", description);
        Assert.Contains("total", description);
        Assert.Contains("750", description);
    }
}

/// <summary>Convenience for running a model's forward pass without recording a graph, in tests and experiments.</summary>
internal static class GptTestExtensions
{
    public static Tensor ForwardNoGrad(this Gpt model, int[] ids, int batch)
    {
        using var _ = GradMode.NoGrad();
        return model.Forward(ids, batch);
    }
}
