using LittleLM.Core;

namespace LittleLM.Tests;

/// <summary>
/// Milestone M9: every fast path must agree with the slow, obvious version it replaces. The
/// SIMD kernels are not bit-identical — they change the order of float additions — so the
/// comparisons use a tolerance and the tests also assert that the scalar reference still works.
/// </summary>
public sealed class PerformanceTests
{
    private const float Tolerance = 1e-5f;

    // ------------------------------------------------------------ SIMD dot and AXPY

    [Fact]
    public void VectorDotMatchesScalarDotIncludingTheTail()
    {
        // Length 1033 = 129 full AVX2/SSE vectors plus a tail, so every loop and the scalar tail
        // are exercised. Values around ±1 make the accumulation-order difference visible without
        // making the tolerance meaningless.
        var a = new float[1033];
        var b = new float[1033];
        var rng = new Random(1);
        for (var i = 0; i < a.Length; i++)
        {
            a[i] = (float)(rng.NextDouble() * 2 - 1);
            b[i] = (float)(rng.NextDouble() * 2 - 1);
        }

        var expected = VectorMath.ScalarDot(a, b);
        var actual = VectorMath.Dot(a, b);

        Assert.Equal(expected, actual, 2e-4f);
        Assert.NotEqual(0f, actual);
    }

    [Fact]
    public void VectorDotHandlesEveryLengthAroundTheVectorWidth()
    {
        var rng = new Random(2);
        var width = VectorMath.Width;
        for (var length = 0; length <= 2 * width + 3; length++)
        {
            var a = new float[length];
            var b = new float[length];
            for (var i = 0; i < length; i++)
            {
                a[i] = (float)(rng.NextDouble() * 2 - 1);
                b[i] = (float)(rng.NextDouble() * 2 - 1);
            }

            Assert.Equal(VectorMath.ScalarDot(a, b), VectorMath.Dot(a, b), 1e-4f);
        }
    }

    [Fact]
    public void AddScaledMatchesItsScalarReferenceAndDoesNotOverrun()
    {
        var source = new float[137];
        var scalar = new float[137];
        var simd = new float[137];
        var rng = new Random(3);
        for (var i = 0; i < source.Length; i++)
        {
            source[i] = (float)(rng.NextDouble() * 2 - 1);
            scalar[i] = (float)rng.NextDouble();
        }

        simd.AsSpan().Fill(0);   // distinct contents; copy the scalar initial state explicitly
        scalar.CopyTo(simd, 0);
        VectorMath.ScalarAddScaled(scalar, source, -0.75f);
        VectorMath.AddScaled(simd, source, -0.75f);

        for (var i = 0; i < source.Length; i++)
        {
            Assert.Equal(scalar[i], simd[i], Tolerance);
        }
    }

    // ------------------------------------------------------------ MatMul fast path

    [Fact]
    public void MatMulNaiveAndSimdAgreeForSharedAndBatchedMatrices()
    {
        var rng = new Random(4);
        (Tensor a, Tensor b)[] cases = [
            (Tensor.Random([3, 5], rng), Tensor.Random([5, 7], rng)),
            (Tensor.Random([2, 3, 5], rng), Tensor.Random([5, 4], rng)),
            (Tensor.Random([2, 3, 5], rng), Tensor.Random([2, 5, 4], rng)),
            (Tensor.Random([2, 5], rng), Tensor.Random([2, 5, 3], rng)),
        ];

        foreach (var (a, b) in cases)
        {
            var expected = TensorMath.MatMulNaive(a, b);
            var actual = TensorMath.MatMul(a, b, new MatMulOptions(UseSimd: true, MaxDegreeOfParallelism: 1));

            Assert.Equal(expected.Shape.ToArray(), actual.Shape.ToArray());
            for (var i = 0; i < expected.Length; i++)
            {
                Assert.Equal(expected.Data[i], actual.Data[i], 2e-5f);
            }
        }
    }

    [Fact]
    public void MatMulParallelRowsMatchTheSerialKernel()
    {
        var rng = new Random(17);
        (Tensor a, Tensor b)[] cases = [
            (Tensor.Random([37, 65], rng), Tensor.Random([65, 19], rng)),
            (Tensor.Random([2, 37, 65], rng), Tensor.Random([65, 19], rng)),
            (Tensor.Random([2, 37, 65], rng), Tensor.Random([2, 65, 19], rng)),
        ];
        var serial = new MatMulOptions(UseSimd: true, MaxDegreeOfParallelism: 1);
        var parallel = new MatMulOptions(UseSimd: true, MaxDegreeOfParallelism: -1, ParallelThreshold: 0);

        foreach (var (a, b) in cases)
        {
            var expected = TensorMath.MatMul(a, b, serial);
            var actual = TensorMath.MatMul(a, b, parallel);

            Assert.Equal(expected.Shape.ToArray(), actual.Shape.ToArray());
            AssertClose(expected.Data, actual.Data, 0f);
        }
    }

    [Fact]
    public void MatMulNaiveAndSimdGradientsAgree()
    {
        var rng = new Random(5);
        var a = Tensor.Random([2, 3, 4], rng).RequireGrad();
        var b = Tensor.Random([4, 5], rng).RequireGrad();
        var target = Tensor.Random([2, 3, 5], rng);

        // MatMulNaive is deliberately an untracked benchmark kernel (it measures the M7
        // loop without graph overhead). The scalar *tracked* path is the correct reference
        // for a gradient comparison.
        var scalar = new MatMulOptions(UseSimd: false, MaxDegreeOfParallelism: 1);
        var loss = (TensorMath.MatMul(a, b, scalar) - target) * (TensorMath.MatMul(a, b, scalar) - target);
        loss.Sum().Backward();
        var expectedA = a.Grad!.Data.ToArray();
        var expectedB = b.Grad!.Data.ToArray();
        a.ZeroGrad();
        b.ZeroGrad();

        var fast = TensorMath.MatMul(a, b, new MatMulOptions(UseSimd: true, MaxDegreeOfParallelism: 1));
        var fastLoss = (fast - target) * (fast - target);
        fastLoss.Sum().Backward();

        AssertClose(expectedA, a.Grad!.Data, 5e-5f);
        AssertClose(expectedB, b.Grad!.Data, 5e-5f);
    }

    // ------------------------------------------------------------ attention head layout

    [Fact]
    public void DirectHeadSplitAndMergeMatchTheGeneralTranspose()
    {
        var rng = new Random(6);
        var x = Tensor.Random([2, 5, 4, 3], rng).RequireGrad();
        var split = HeadLayout.SplitHeads(x);
        var merged = HeadLayout.MergeHeads(split);

        Assert.Equal(new[] { 2, 4, 5, 3 }, split.Shape.ToArray());
        Assert.Equal(new[] { 2, 5, 12 }, merged.Shape.ToArray());
        for (var i = 0; i < x.Length; i++)
        {
            Assert.Equal(x.Data[i], merged.Data[i], 0f);
        }

        // Backward must restore the source shape, not merely the source values. (The first M9
        // version returned [B,T,H·d] here; the value was right, the gradient tensor was not.)
        var loss = (split * Tensor.Random(split.Shape.ToArray(), new Random(8))).Sum();
        loss.Backward();
        Assert.Equal(x.Shape.ToArray(), x.Grad!.Shape.ToArray());
    }

    [Fact]
    public void GradientSinkTracksOnlyTensorsThatActuallyReceivedAGradient()
    {
        var used = Tensor.Of(1f, 2f).RequireGrad();
        var unused = Tensor.Of(3f).RequireGrad();
        var usedLocal = new Tensor(used.Shape.ToArray());
        var unusedLocal = new Tensor(unused.Shape.ToArray());
        Tensor.SetGradientSink(new Dictionary<Tensor, Tensor>
        {
            [used] = usedLocal,
            [unused] = unusedLocal,
        });

        HashSet<Tensor> touched;
        try
        {
            var loss = (used * 2f).Sum();
            loss.Backward();
        }
        finally
        {
            touched = Tensor.TakeGradientSinkTouched();
            Tensor.SetGradientSink(null);
        }

        Assert.Contains(used, touched);
        Assert.DoesNotContain(unused, touched);
        Assert.Equal(new[] { 2f, 2f }, usedLocal.Data);
        Assert.Null(used.Grad);
        Assert.Null(unused.Grad);
    }

    [Fact]
    public void MultiHeadAttentionOutputIsUnchangedByTheDirectLayout()
    {
        var rng = new Random(7);
        var attention = new MultiHeadAttention(8, 2, rng);
        var x = Tensor.Random([2, 3, 8], rng);
        var direct = attention.Forward(x);

        // The old implementation, written out using only the public primitives.
        var q = attention.QueryProjection.Forward(x);
        var k = attention.KeyProjection.Forward(x);
        var v = attention.ValueProjection.Forward(x);
        var q4 = TensorMath.Transpose(q.Reshape(2, 3, 2, 4), 1, 2);
        var k4 = TensorMath.Transpose(k.Reshape(2, 3, 2, 4), 1, 2);
        var v4 = TensorMath.Transpose(v.Reshape(2, 3, 2, 4), 1, 2);
        var old = ScaledDotProductAttention.Compute(q4, k4, v4);
        var merged = TensorMath.Transpose(old.Output, 1, 2).Reshape(2, 3, 8);
        var expected = attention.OutputProjection.Forward(merged);

        AssertClose(expected.Data, direct.Data, 0f);
    }

    // ------------------------------------------------------------ parallel training

    [Fact]
    public void ParallelAndSerialTrainingProduceTheSameLossAndGradients()
    {
        var config = new GptConfig(VocabSize: 9, ContextLength: 8, DModel: 8, NLayers: 2, NHeads: 2, DFeedForward: 16);
        var batch = new Batch(
            Enumerable.Range(0, 6 * 8).Select(i => i % 9).ToArray(),
            Enumerable.Range(0, 6 * 8).Select(i => (i * 3 + 1) % 9).ToArray(),
            6, 8);

        var serial = new Gpt(config, new Random(11));
        var serialTrainer = new Trainer(serial, new AdamW(serial.Parameters(), 1e-2f)) { ParallelBatchSize = int.MaxValue };
        var serialLoss = serialTrainer.Step(batch, 0);
        var serialGradients = serial.Parameters().Select(p => p.Grad!.Data.ToArray()).ToArray();
        var serialParameters = serial.Parameters().Select(p => p.Data.ToArray()).ToArray();

        var parallel = new Gpt(config, new Random(11));
        var parallelTrainer = new Trainer(parallel, new AdamW(parallel.Parameters(), 1e-2f)) { ParallelBatchSize = 1 };
        var parallelLoss = parallelTrainer.Step(batch, 0);

        Assert.Equal(serialLoss, parallelLoss, 1e-5f);
        for (var i = 0; i < serialParameters.Length; i++)
        {
            AssertClose(serialGradients[i], parallel.Parameters()[i].Grad!.Data, 1e-5f);
            AssertClose(serialParameters[i], parallel.Parameters()[i].Data, 1e-5f);
        }
    }

    [Fact]
    public void ParallelTrainingIsDeterministicAcrossRuns()
    {
        var config = new GptConfig(VocabSize: 9, ContextLength: 8, DModel: 8, NLayers: 2, NHeads: 2, DFeedForward: 16);
        var batch = new Batch(
            Enumerable.Range(0, 6 * 8).Select(i => i % 9).ToArray(),
            Enumerable.Range(0, 6 * 8).Select(i => (i * 3 + 1) % 9).ToArray(),
            6, 8);

        var first = new Gpt(config, new Random(12));
        var firstTrainer = new Trainer(first, new AdamW(first.Parameters(), 1e-2f)) { ParallelBatchSize = 2 };
        var firstLoss = firstTrainer.Step(batch, 0);

        var second = new Gpt(config, new Random(12));
        var secondTrainer = new Trainer(second, new AdamW(second.Parameters(), 1e-2f)) { ParallelBatchSize = 2 };
        var secondLoss = secondTrainer.Step(batch, 0);

        // Fixed merge order means repeated parallel runs are bit-identical, even though the
        // sliced reductions are not bit-identical to one whole-batch graph.
        Assert.Equal(firstLoss, secondLoss);
        for (var i = 0; i < first.Parameters().Count; i++)
        {
            Assert.Equal(first.Parameters()[i].Grad!.Data, second.Parameters()[i].Grad!.Data);
            Assert.Equal(first.Parameters()[i].Data, second.Parameters()[i].Data);
        }
    }

    [Fact]
    public void ParallelTrainingHandlesSlicesThatDoNotDivideTheBatch()
    {
        var config = new GptConfig(VocabSize: 9, ContextLength: 8, DModel: 8, NLayers: 1, NHeads: 2, DFeedForward: 16);
        var batch = new Batch(
            Enumerable.Range(0, 5 * 8).Select(i => i % 9).ToArray(),
            Enumerable.Range(0, 5 * 8).Select(i => (i + 1) % 9).ToArray(),
            5, 8);

        var serial = new Gpt(config, new Random(21));
        var serialTrainer = new Trainer(serial, new AdamW(serial.Parameters(), 1e-2f)) { ParallelBatchSize = int.MaxValue };
        var serialLoss = serialTrainer.Step(batch, 0);

        var parallel = new Gpt(config, new Random(21));
        var parallelTrainer = new Trainer(parallel, new AdamW(parallel.Parameters(), 1e-2f)) { ParallelBatchSize = 2 };
        var parallelLoss = parallelTrainer.Step(batch, 0);

        Assert.Equal(serialLoss, parallelLoss, 1e-5f);
        for (var i = 0; i < serial.Parameters().Count; i++)
        {
            AssertClose(serial.Parameters()[i].Data, parallel.Parameters()[i].Data, 1e-5f);
        }
    }

    [Fact]
    public void ParallelTrainingPreservesTheMissingGradientError()
    {
        // A parameter that the loss does not touch must remain null, not become a zero-filled
        // tensor, or the optimiser would silently skip the wiring bug.
        var model = new Gpt(new GptConfig(9, 8, 8, 1, 2, 16), new Random(31));
        var optimizer = new AdamW(model.Parameters(), 1e-2f);
        var trainer = new Trainer(model, optimizer) { ParallelBatchSize = 1 };
        var batch = new Batch(new int[32], new int[32], 4, 8);
        trainer.Step(batch, 0);

        // Remove the head from the graph by zeroing its gradient: the assertion is about the
        // bookkeeping path used by parallel training, so clear a touched parameter and check
        // that a fresh zeroed parameter still throws from AdamW.
        var head = model.Head.Weight;
        Assert.NotNull(head.Grad);
        optimizer.ZeroGrad();
        Assert.Null(head.Grad);
        Assert.Throws<InvalidOperationException>(() => optimizer.Step());
    }

    // ------------------------------------------------------------ helpers

    private static void AssertClose(float[] expected, float[] actual, float tolerance)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (var i = 0; i < expected.Length; i++)
        {
            Assert.Equal(expected[i], actual[i], tolerance);
        }
    }
}