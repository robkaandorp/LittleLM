using LittleLM.Core;

namespace LittleLM.Tests;

/// <summary>
/// Attention: hand-computed examples for the formula, the causal mask, multi-head slicing,
/// gradients, and the behavioural test from §2 — a model that must look at the previous token.
/// </summary>
public sealed class AttentionTests
{
    private const float Epsilon = 1e-6f;

    // ------------------------------------------------------------ scaled dot-product attention

    [Fact]
    public void HandComputedSingleHead()
    {
        // d_head = 1, so every score is a single product and the scale is 1/√1 = 1.
        //   q = [[1], [ln 2]],  k = [[1], [0]]  →  scores = q·kᵀ = [[1·1, 1·0], [ln 2·1, ln 2·0]] = [[1, 0], [ln 2, 0]]
        //   causal mask       →  [[1, −∞], [ln 2, 0]]
        //   softmax per row   →  row 0: softmax([1]) = [1, 0]      row 1: softmax([ln 2, 0]) = [2, 1]/3 = [2/3, 1/3]
        //   v = [[10, 20], [30, 40]]
        //   output = weights·v →  row 0: 1·[10, 20] = [10, 20]
        //                         row 1: 2/3·[10, 20] + 1/3·[30, 40] = [20/3 + 10, 40/3 + 40/3] = [50/3, 80/3]
        //   (the author's first attempt wrote 40/3 + 20 for the second component — the code disagreed, and the
        //   code was right: ⅔ of 20 plus ⅓ of 40 is 80/3, not 100/3. The M1 lesson, a third time.)
        var q = new Tensor([1, 2, 1], [1f, MathF.Log(2f)]);
        var k = new Tensor([1, 2, 1], [1f, 0f]);
        var v = new Tensor([1, 2, 2], [10f, 20f, 30f, 40f]);

        var result = ScaledDotProductAttention.Compute(q, k, v);

        Assert.Equal(new[] { 1, 2, 2 }, result.Output.Shape.ToArray());
        Assert.Equal(new[] { 1, 2, 2 }, result.AttentionWeights.Shape.ToArray());
        Assert.Equal(new float[] { 1f, 0f, 2f / 3f, 1f / 3f }, result.AttentionWeights.Data);
        EqualUpToRounding(new float[] { 10f, 20f, 50f / 3f, 80f / 3f }, result.Output.Data);   // a few float ulps apart
    }

    private static void EqualUpToRounding(float[] expected, float[] actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (var i = 0; i < expected.Length; i++)
        {
            Assert.Equal(expected[i], actual[i], 1e-5f);
        }
    }

    [Fact]
    public void ScoresAreScaledByOneOverTheSquareRootOfTheHeadWidth()
    {
        // d_head = 2 → scale 1/√2. With q = [[1, 0], [1, 1]] and k = [[1, 1], [0, 0]]:
        //   s[1, 0] = (1·1 + 1·1) / √2 = √2,  s[1, 1] = 0  →  softmax([√2, 0])[0] = e^√2 / (e^√2 + 1) = 1 / (1 + e^−√2) ≈ 0.8044
        //   Without the scale the score would be 2 and the weight 1/(1 + e^−2) ≈ 0.8808 — a different number,
        //   which is what tells us the division by √d really happened.
        var q = new Tensor([1, 2, 2], [1f, 0f, 1f, 1f]);
        var k = new Tensor([1, 2, 2], [1f, 1f, 0f, 0f]);
        var v = Tensor.Zeros(1, 2, 2);

        var w = ScaledDotProductAttention.Compute(q, k, v).AttentionWeights;

        Assert.Equal(1f / (1f + MathF.Exp(-MathF.Sqrt(2f))), w[0, 1, 0], Epsilon);
        Assert.NotEqual(1f / (1f + MathF.Exp(-2f)), w[0, 1, 0]);
    }

    [Fact]
    public void ScalingKeepsTheSoftmaxFromSaturating()
    {
        // Components of q and k drawn uniformly from (−1, 1): a dot product of width d has a typical size
        // ≈ √d (here: score spread 1.4 at d = 16, 6.1 at d = 256). Unscaled, the scores spread further apart
        // as d grows and the softmax approaches "all weight on one position" — a peak with (almost) no
        // gradient left to learn *which* position to look at. Dividing by √d undoes exactly that growth.
        // Measured: the average largest weight per row is 0.49 unscaled at d = 16 and 0.83 at d = 256,
        // but 0.24 scaled at d = 256 (a uniform row would give 1/6 ≈ 0.17).
        static float MeanRowMaximum(int d, bool scale, Random rand)
        {
            var q = Tensor.Random([6, d], rand);
            var k = Tensor.Random([6, d], rand);
            var scores = TensorMath.MatMul(q, TensorMath.Transpose(k));
            return TensorMath.Softmax(scale ? scores * (1f / MathF.Sqrt(d)) : scores).Max(1).Mean()[0];
        }

        var rand = new Random(3);
        var unscaled16 = MeanRowMaximum(16, scale: false, rand);
        rand = new Random(3);
        var unscaled256 = MeanRowMaximum(256, scale: false, rand);
        rand = new Random(3);
        var scaled256 = MeanRowMaximum(256, scale: true, rand);

        Assert.True(unscaled256 > unscaled16 + 0.2f, $"unscaled: {unscaled16:F2} at d=16, {unscaled256:F2} at d=256");
        Assert.True(scaled256 < 0.35f, $"scaled at d=256: {scaled256:F2}");
    }

    [Fact]
    public void CausalMaskForbidsLookingAhead()
    {
        var q = GradientCheck.Random([2, 3, 2], 1);
        var k = GradientCheck.Random([2, 3, 2], 2);
        var v = GradientCheck.Random([2, 3, 2], 3);

        var w = ScaledDotProductAttention.Compute(q, k, v).AttentionWeights;

        Assert.Equal(new[] { 2, 3, 3 }, w.Shape.ToArray());
        for (var b = 0; b < 2; b++)
        {
            for (var i = 0; i < 3; i++)
            {
                Assert.Equal(1f, w[b, i, 0] + w[b, i, 1] + w[b, i, 2], Epsilon);   // a distribution over the past
                for (var j = 0; j < 3; j++)
                {
                    if (j > i)
                    {
                        Assert.Equal(0f, w[b, i, j]);   // exactly zero, not "very small"
                    }
                    else
                    {
                        Assert.True(w[b, i, j] > 0f);
                    }
                }
            }
        }

        Assert.Equal(new float[] { 1f, 0f, 0f }, w.Data.AsSpan(0, 3).ToArray());   // position 0 can only see itself
    }

    [Fact]
    public void WithoutTheMaskEveryPositionSeesTheWholeSequence()
    {
        var q = GradientCheck.Random([1, 3, 2], 1);
        var k = GradientCheck.Random([1, 3, 2], 2);
        var v = GradientCheck.Random([1, 3, 2], 3);

        var w = ScaledDotProductAttention.Compute(q, k, v, causal: false).AttentionWeights;

        Assert.True(w[0, 0, 2] > 0f);
        Assert.Equal(TensorMath.Softmax(TensorMath.MatMul(q, TensorMath.Transpose(k, 1, 2)) * (1f / MathF.Sqrt(2f))).Data, w.Data);
    }

    [Fact]
    public void AttentionRejectsIncompatibleShapes()
    {
        var q = new Tensor(2, 3, 4);
        var k = new Tensor(2, 3, 4);
        var v = new Tensor(2, 3, 4);

        Assert.Throws<ShapeException>(() => ScaledDotProductAttention.Compute(q, k, new Tensor(2, 4, 4)));     // key width ≠ query width
        Assert.Throws<ShapeException>(() => ScaledDotProductAttention.Compute(q, k, new Tensor(2, 5, 4)));     // more values than queries
        Assert.Throws<ShapeException>(() => ScaledDotProductAttention.Compute(q, new Tensor(1, 3, 4), v));      // batch sizes differ
        Assert.Throws<ShapeException>(() => ScaledDotProductAttention.Compute(Tensor.Of(1f), Tensor.Of(1f), Tensor.Of(1f)));   // rank 1 is not a sequence
    }

    // ------------------------------------------------------------ multi-head attention

    [Fact]
    public void MultiHeadHandComputedExample()
    {
        // d_model = 2, 2 heads of width 1, batch 1, context 3, x_t = [1, t]:
        //   W_q = W_k = 0 (biases 0)        → all scores 0 → every head spreads its weight uniformly over j ≤ i
        //   W_v = [[1, 0], [10, 0]]         → v_t = [1 + 10·t, 0]; head 0 sees 1 + 10·t, head 1 sees 0
        //   head 0, row i: mean over j ≤ i of (1 + 10 j) = 1 + 10·(0 + … + i)/(i + 1) = 1 + 5·i → [1, 6, 11]
        //   head 1, row i: 0
        //   concatenated: [1 + 5·i, 0];  W_o = [[0, 1], [1, 0]] swaps the two → output_t = [0, 1 + 5·t]
        var attn = new MultiHeadAttention(2, 2, new Random(1));
        Array.Clear(attn.QueryProjection.Weight.Data);
        Array.Clear(attn.KeyProjection.Weight.Data);
        new float[] { 1f, 0f, 10f, 0f }.CopyTo(attn.ValueProjection.Weight.Data);
        new float[] { 0f, 1f, 1f, 0f }.CopyTo(attn.OutputProjection.Weight.Data);
        var x = new Tensor([1, 3, 2], [1f, 0f, 1f, 1f, 1f, 2f]);

        var result = attn.ForwardWithWeights(x);

        Assert.Equal(new float[] { 0f, 1f, 0f, 6f, 0f, 11f }, result.Output.Data);
        Assert.Equal(new[] { 1, 2, 3, 3 }, result.AttentionWeights.Shape.ToArray());
        Assert.Equal(new float[] { 1f, 0f, 0f, 1f / 2f, 1f / 2f, 0f, 1f / 3f, 1f / 3f, 1f / 3f }, result.AttentionWeights.Data.AsSpan(0, 9).ToArray());
        Assert.Equal(new float[] { 1f, 0f, 0f, 1f / 2f, 1f / 2f, 0f, 1f / 3f, 1f / 3f, 1f / 3f }, result.AttentionWeights.Data.AsSpan(9, 9).ToArray());
    }

    [Fact]
    public void HeadsSeeDifferentSlicesOfTheSameProjection()
    {
        // Only the second width-slice of W_v is non-zero, so only head 1 carries values; with W_o = identity
        // the output is [head 0, head 1] = [0, value of head 1] — the concatenation order, not a reshape accident.
        var attn = new MultiHeadAttention(2, 2, new Random(2));
        Array.Clear(attn.QueryProjection.Weight.Data);
        Array.Clear(attn.KeyProjection.Weight.Data);
        Array.Clear(attn.ValueProjection.Weight.Data);
        Array.Clear(attn.OutputProjection.Weight.Data);
        attn.ValueProjection.Weight.Data[3] = 1f;    // W_v[1, 1] = 1 → v = [0, x[1]]: head 1 carries x[1], head 0 nothing
        attn.OutputProjection.Weight.Data[0] = 1f;   // W_o = identity: the output is the concatenation itself
        attn.OutputProjection.Weight.Data[3] = 1f;
        var x = new Tensor([1, 2, 2], [5f, 7f, 6f, 8f]);

        var y = attn.Forward(x);

        // Row 0 sees only itself: [0, 7]. Row 1 averages both uniformly: [0, 7.5].
        Assert.Equal(new float[] { 0f, 7f, 0f, 7.5f }, y.Data);
    }

    [Fact]
    public void ShapesAndParameterCount()
    {
        var attn = new MultiHeadAttention(8, 4, new Random(3));

        Assert.Equal(2, attn.HeadDim);
        var y = attn.Forward(new Tensor(2, 5, 8));
        Assert.Equal(new[] { 2, 5, 8 }, y.Shape.ToArray());
        Assert.Equal(new[] { 2, 4, 5, 5 }, attn.ForwardWithWeights(new Tensor(2, 5, 8)).AttentionWeights.Shape.ToArray());

        // Four projections of 8×8 weights plus four biases of 8: 4·(64 + 8) = 288.
        Assert.Equal(288, attn.ParameterCount());
    }

    [Fact]
    public void InvalidConfigurationsAreRejected()
    {
        Assert.Throws<ArgumentException>(() => new MultiHeadAttention(8, 3, new Random(4)));
        Assert.Throws<ArgumentException>(() => new MultiHeadAttention(8, 0, new Random(4)));

        var attn = new MultiHeadAttention(8, 4, new Random(4));
        Assert.Throws<ShapeException>(() => attn.Forward(new Tensor(5, 8)));        // a batch dimension is required
        Assert.Throws<ShapeException>(() => attn.Forward(new Tensor(2, 5, 4)));     // wrong width
    }

    // ------------------------------------------------------------ causality: the future cannot leak into the past

    [Fact]
    public void ChangingAFutureTokenCannotChangeAnEarlierOutput()
    {
        var attn = new MultiHeadAttention(4, 2, new Random(5));
        var x = GradientCheck.Random([1, 5, 4], 6);
        var before = attn.ForwardNoGrad(x);

        for (var j = 0; j < 4; j++)
        {
            x[0, 4, j] += 3f;   // rewrite the last token
        }

        var after = attn.ForwardNoGrad(x);

        Assert.Equal(before.Data.AsSpan(0, 16).ToArray(), after.Data.AsSpan(0, 16).ToArray());   // positions 0 … 3, exactly
        Assert.NotEqual(before.Data.AsSpan(16, 4).ToArray(), after.Data.AsSpan(16, 4).ToArray());   // position 4 did change
    }

    [Fact]
    public void NoGradientFlowsFromAnEarlierLossIntoAFutureToken()
    {
        // The loss of the first three positions only: their gradient must stop before the last two tokens.
        var attn = new MultiHeadAttention(4, 2, new Random(7));
        var x = GradientCheck.Random([1, 5, 4], 8).RequireGrad();
        var mask = new Tensor(1, 5, 4);
        for (var i = 0; i < 12; i++)
        {
            mask.Data[i] = 1f;   // positions 0 … 2
        }

        (attn.Forward(x) * mask).Sum().Backward();

        Assert.Contains(x.Grad!.Data.AsSpan(0, 12).ToArray(), g => g != 0f);
        Assert.Equal(new float[8], x.Grad.Data.AsSpan(12, 8).ToArray());
    }

    // ------------------------------------------------------------ gradients

    [Fact]
    public void GradientCheckForCausalAttention() => GradientCheck.Check(
        a => ScaledDotProductAttention.Compute(a[0], a[1], a[2]).Output,
        GradientCheck.Random([2, 3, 4], 1), GradientCheck.Random([2, 3, 4], 2), GradientCheck.Random([2, 3, 4], 3));

    [Fact]
    public void GradientCheckForUnmaskedAttention() => GradientCheck.Check(
        a => ScaledDotProductAttention.Compute(a[0], a[1], a[2], causal: false).Output,
        GradientCheck.Random([2, 3, 4], 1), GradientCheck.Random([2, 3, 4], 2), GradientCheck.Random([2, 3, 4], 3));

    [Fact]
    public void GradientCheckForMultiHeadAttentionWrtItsInput() => GradientCheck.Check(
        a => new MultiHeadAttention(4, 2, new Random(9)).Forward(a[0]),
        GradientCheck.Random([2, 3, 4], 10));

    [Fact]
    public void GradientCheckForEveryParameterOfTwoHeads() =>
        GradientCheck.Check(new MultiHeadAttention(4, 2, new Random(11)), GradientCheck.Random([2, 3, 4], 12));

    [Fact]
    public void GradientCheckForEveryParameterOfOneHeadOfWidthOne() =>
        GradientCheck.Check(new MultiHeadAttention(4, 4, new Random(13)), GradientCheck.Random([1, 3, 4], 14));

    [Fact]
    public void GradientCheckForTheGeneralTranspose() => GradientCheck.Check(
        a => TensorMath.Transpose(a[0], 0, 2),
        GradientCheck.Random([2, 3, 4], 15));

    [Fact]
    public void GradientCheckForMaskedSoftmax() => GradientCheck.Check(
        a => TensorMath.Softmax(TensorMath.ApplyCausalMask(a[0])),
        GradientCheck.Random([2, 4, 4], 16, 2f));

    // ------------------------------------------------------------ learning: attention must use the previous token

    [Fact]
    public void OneLayerOneHeadModelLearnsToCopyThePreviousToken()
    {
        // Random sequences over a 6-symbol alphabet; the target at every position t ≥ 1 is the token at t − 1.
        // The model is token + position embeddings → one attention head → a linear readout. Nothing in it
        // processes positions individually except attention: the only way to know the previous token is to
        // look at it. The design document's claim is that attention is what lets information travel between
        // positions — this test makes the model do exactly that.
        var model = new CopyPreviousModel(vocab: 6, dim: 16, context: 8, seed: 5);

        for (var step = 0; step < 300; step++)
        {
            model.TrainStep(batch: 32, learningRate: 0.1f);
        }

        var (loss, accuracy) = model.Evaluate(batch: 64);

        Assert.True(accuracy > 0.98f, $"accuracy {accuracy:P1}");
        Assert.True(loss < 0.2f, $"loss {loss:F3}");

        // And it does so by *looking at* the previous token: every query puts most of its weight on key t − 1.
        var weights = model.AttentionWeights([0, 1, 2, 3, 4, 5, 0, 1]);
        for (var t = 1; t < 8; t++)
        {
            Assert.True(weights[0, 0, t, t - 1] > 0.4f, $"row {t}: weight on the previous token {weights[0, 0, t, t - 1]:F3}");
        }
    }

    [Fact]
    public void WithoutAttentionTheSameTaskCannotBeLearned()
    {
        // The same embeddings and the same readout, but no attention: the readout sees one position at a
        // time and the previous token is simply not in its input. The best it can do is the uniform
        // distribution, loss ln 6 ≈ 1.79 — the attention-free twin of the model above.
        var model = new CopyPreviousModel(vocab: 6, dim: 16, context: 8, seed: 5, withAttention: false);

        for (var step = 0; step < 300; step++)
        {
            model.TrainStep(batch: 32, learningRate: 0.1f);
        }

        var (loss, _) = model.Evaluate(batch: 64);

        Assert.True(loss > 1.6f, $"loss {loss:F3} (uniform would be {MathF.Log(6f):F3})");
    }

    /// <summary>
    /// The smallest attention-only language model: embeddings → (one attention head) → logits,
    /// trained on "the previous token". Used by the two tests above.
    /// </summary>
    private sealed class CopyPreviousModel
    {
        private readonly int _vocab;
        private readonly int _context;
        private readonly Random _rng;
        private readonly Embedding _tokens;
        private readonly PositionalEmbedding _positions;
        private readonly MultiHeadAttention? _attention;
        private readonly Linear _head;

        public CopyPreviousModel(int vocab, int dim, int context, int seed, bool withAttention = true)
        {
            _vocab = vocab;
            _context = context;
            _rng = new Random(seed);
            _tokens = new Embedding(vocab, dim, _rng, std: 0.5f);
            _positions = new PositionalEmbedding(context, dim, _rng, std: 0.5f);
            _attention = withAttention ? new MultiHeadAttention(dim, 1, _rng) : null;
            _head = new Linear(dim, vocab, _rng);
        }

        private List<Tensor> Parameters() =>
            _attention is null
                ? [.. _tokens.Parameters(), .. _positions.Parameters(), .. _head.Parameters()]
                : [.. _tokens.Parameters(), .. _positions.Parameters(), .. _attention.Parameters(), .. _head.Parameters()];

        private Tensor Forward(int[] ids, int batch)
        {
            var x = _tokens.Forward(ids, batch, _context) + _positions.Forward(_context, batch);
            var y = _attention is null ? x : _attention.Forward(x);
            return _head.Forward(y).Reshape(batch * _context, _vocab);
        }

        /// <summary>One SGD step on a fresh random batch. Returns the loss before the update.</summary>
        public float TrainStep(int batch, float learningRate)
        {
            var (ids, targets) = Sample(batch);
            var logits = Forward(ids, batch);
            var picked = Select(logits, batch);
            var loss = Functions.CrossEntropyLoss(picked, targets);

            var parameters = Parameters();
            foreach (var p in parameters)
            {
                p.ZeroGrad();
            }

            loss.Backward();
            new Sgd(parameters, learningRate).Step();
            return loss[0];
        }

        public (float Loss, float Accuracy) Evaluate(int batch)
        {
            using var _ = GradMode.NoGrad();
            var (ids, targets) = Sample(batch);
            var picked = Select(Forward(ids, batch), batch);
            var loss = Functions.CrossEntropyLoss(picked, targets)[0];

            var correct = 0;
            for (var r = 0; r < targets.Length; r++)
            {
                var best = 0;
                for (var c = 1; c < _vocab; c++)
                {
                    if (picked[r, c] > picked[r, best])
                    {
                        best = c;
                    }
                }

                if (best == targets[r])
                {
                    correct++;
                }
            }

            return (loss, (float)correct / targets.Length);
        }

        public Tensor AttentionWeights(int[] ids)
        {
            using var _ = GradMode.NoGrad();
            return _attention!.ForwardWithWeights(_tokens.Forward(ids, 1, _context) + _positions.Forward(_context, 1)).AttentionWeights;
        }

        private (int[] ids, int[] targets) Sample(int batch)
        {
            var ids = new int[batch * _context];
            var targets = new int[batch * (_context - 1)];
            for (var b = 0; b < batch; b++)
            {
                for (var t = 0; t < _context; t++)
                {
                    var id = _rng.Next(_vocab);
                    ids[b * _context + t] = id;
                    if (t >= 1)
                    {
                        targets[b * (_context - 1) + t - 1] = ids[b * _context + t - 1];
                    }
                }
            }

            return (ids, targets);
        }

        /// <summary>Keeps rows t ≥ 1 of every batch element: a block-diagonal one-hot matrix times the logits.</summary>
        private Tensor Select(Tensor logits, int batch)
        {
            var selection = new Tensor(batch * (_context - 1), batch * _context);
            for (var b = 0; b < batch; b++)
            {
                for (var t = 1; t < _context; t++)
                {
                    selection[b * (_context - 1) + t - 1, b * _context + t] = 1f;
                }
            }

            return TensorMath.MatMul(selection, logits);
        }
    }
}
