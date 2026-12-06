using LittleLM.Core;

namespace LittleLM.Tests;

/// <summary>Embeddings: lookup, its one-hot equivalence, gradients, and why positions are needed.</summary>
public sealed class EmbeddingTests
{
    private static Embedding SmallTable()
    {
        // vocab 4, dim 3, rows filled with recognisable numbers: row v = [v, 10v, 100v]
        var data = new float[12];
        for (var v = 0; v < 4; v++)
        {
            data[v * 3] = v;
            data[v * 3 + 1] = 10 * v;
            data[v * 3 + 2] = 100 * v;
        }

        return new Embedding(new Tensor([4, 3], data));
    }

    // ------------------------------------------------------------ lookup

    [Fact]
    public void LookupCopiesRowsById()
    {
        var e = SmallTable();

        var x = e.Forward([2, 0, 3], 3);

        Assert.Equal(new[] { 3, 3 }, x.Shape.ToArray());
        Assert.Equal(new float[] { 2, 20, 200, 0, 0, 0, 3, 30, 300 }, x.Data);
    }

    [Fact]
    public void LookupShapesASequenceAndABatch()
    {
        var e = new Embedding(5, 4, new Random(1));

        Assert.Equal(new[] { 7, 4 }, e.Forward(new int[7], 7).Shape.ToArray());
        Assert.Equal(new[] { 2, 7, 4 }, e.Forward(new int[14], 2, 7).Shape.ToArray());
    }

    [Fact]
    public void LookupRejectsBadIdsAndShapes()
    {
        var e = SmallTable();

        Assert.Throws<ShapeException>(() => e.Forward([4], 1));
        Assert.Throws<ShapeException>(() => e.Forward([0, 1], 3));
    }

    [Fact]
    public void WrappedTableMustBeRankTwo()
    {
        Assert.Throws<ShapeException>(() => new Embedding(Tensor.Zeros(4)));
    }

    // ------------------------------------------------------------ lookup == one-hot · table

    [Fact]
    public void LookupEqualsOneHotTimesTable()
    {
        var e = SmallTable();

        var lookup = e.Forward([3, 1, 1, 0], 4);
        var dense = e.ForwardAsOneHot([3, 1, 1, 0]);

        Assert.Equal(lookup.Data, dense.Data);
    }

    [Fact]
    public void LookupEqualsOneHotTimesTableOnRandomTables()
    {
        var e = new Embedding(65, 16, new Random(2));
        int[] ids = [3, 64, 0, 7, 7, 31, 3];

        var lookup = e.Forward(ids, ids.Length);
        var dense = e.ForwardAsOneHot(ids);

        for (var i = 0; i < lookup.Length; i++)
        {
            Assert.Equal(dense.Data[i], lookup.Data[i], 1e-5f);   // same math, float rounding may differ in the last bits
        }
    }

    [Fact]
    public void OneHotShapeAndContents()
    {
        var one = TensorMath.OneHot([2, 0, 2], 4);

        Assert.Equal(new[] { 3, 4 }, one.Shape.ToArray());
        Assert.Equal(new float[] { 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 1, 0 }, one.Data);
        Assert.Throws<ShapeException>(() => TensorMath.OneHot([4], 4));
    }

    // ------------------------------------------------------------ parameters and gradients

    [Fact]
    public void ParameterCountIsVocabTimesDim()
    {
        var e = new Embedding(65, 128, new Random(3));

        Assert.Equal(65 * 128, e.ParameterCount());
        Assert.Single(e.Parameters());
        Assert.True(e.Table.RequiresGrad);
    }

    [Fact]
    public void InitialTableIsCentred()
    {
        var e = new Embedding(500, 100, new Random(4), std: 0.02f);

        var mean = e.Table.Sum()[0] / e.Table.Length;
        var variance = ((e.Table * e.Table).Sum()[0] / e.Table.Length) - mean * mean;

        Assert.True(MathF.Abs(mean) < 0.002f, $"mean {mean}");
        Assert.InRange(MathF.Sqrt(variance), 0.018f, 0.022f);
    }

    [Fact]
    public void GradientCheckForLookup()
    {
        var e = new Embedding(6, 4, new Random(5));
        int[] ids = [1, 4, 1, 0, 4, 4];

        GradientCheck.Check(_ => e.Forward(ids, 2, 3), e.Table);
    }

    [Fact]
    public void GradientScattersToTheRowsThatWereUsed()
    {
        var e = SmallTable();
        var x = e.Forward([2, 0, 2], 3);

        // L = Σ of all outputs: row 2 is used twice and collects 2 per element; row 0 once.
        x.Sum().Backward();

        Assert.Equal(new float[] { 1, 1, 1, 0, 0, 0, 2, 2, 2, 0, 0, 0 }, e.Table.Grad!.Data);
    }

    [Fact]
    public void GradientFlowsIntoALaterLayer()
    {
        var e = new Embedding(5, 3, new Random(6));
        var linear = new Linear(3, 2, new Random(7));

        var y = linear.Forward(e.Forward([1, 2], 2));
        Losses.MeanSquaredError(y, Tensor.Zeros(2, 2)).Backward();

        Assert.NotNull(e.Table.Grad);
        Assert.Contains(e.Table.Grad.Data, g => g != 0f);
    }

    // ------------------------------------------------------------ positional embeddings

    [Fact]
    public void PositionalRowsAreTheFirstRowsOfTheTable()
    {
        var p = new PositionalEmbedding(10, 3, new Random(8));
        new float[] { 0, 0, 0, 1, 1, 1, 2, 2, 2 }.CopyTo(p.Table.Table.Data);

        var pos = p.Forward(3);

        Assert.Equal(new[] { 3, 3 }, pos.Shape.ToArray());
        Assert.Equal(new float[] { 0, 0, 0, 1, 1, 1, 2, 2, 2 }, pos.Data);
    }

    [Fact]
    public void PositionalEmbeddingsReplicateAcrossBatches()
    {
        var p = new PositionalEmbedding(8, 2, new Random(9));

        var pos = p.Forward(4, 2, 3);   // batch shape [2, 3], length 4

        Assert.Equal(new[] { 2, 3, 4, 2 }, pos.Shape.ToArray());
        var rows = p.Table.Table;
        for (var b = 0; b < 6; b++)
        {
            for (var t = 0; t < 4; t++)
            {
                Assert.Equal(rows.Data.AsSpan(t * 2, 2).ToArray(), pos.Data.AsSpan((b * 4 + t) * 2, 2).ToArray());
            }
        }
    }

    [Fact]
    public void PositionalEmbeddingParameterCountIsMaxLengthTimesDim()
    {
        var p = new PositionalEmbedding(128, 64, new Random(10));

        Assert.Equal(128 * 64, p.ParameterCount());
    }

    [Fact]
    public void PositionalEmbeddingGradientCheck()
    {
        var p = new PositionalEmbedding(5, 3, new Random(11));

        GradientCheck.Check(_ => p.Forward(4, 2), p.Table.Table);
    }

    [Fact]
    public void PositionalEmbeddingRejectsTooLongAContext()
    {
        var p = new PositionalEmbedding(4, 2, new Random(12));

        Assert.Throws<ShapeException>(() => p.Forward(5));
    }

    // ------------------------------------------------------------ why positions matter

    [Fact]
    public void WithoutPositionsAModelIsBlindToTokenOrder()
    {
        // Token embeddings + mean pooling + a linear layer. Nothing in this pipeline knows the
        // position of a token, so permuting the input must leave the output unchanged.
        var rng = new Random(13);
        var e = new Embedding(10, 8, rng);
        var head = new Linear(8, 3, rng);
        int[] ids = [1, 2, 3, 4, 5];

        using (GradMode.NoGrad())
        {
            var forward = TensorMath.MatMul(e.Forward(ids, 5).Mean(0).Reshape(1, 8), head.Weight);
            var shuffled = TensorMath.MatMul(e.Forward([4, 1, 5, 3, 2], 5).Mean(0).Reshape(1, 8), head.Weight);

            Assert.Equal(forward.Data, shuffled.Data);
        }
    }

    private static void EqualUpToRounding(float[] expected, float[] actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (var i = 0; i < expected.Length; i++)
        {
            Assert.Equal(expected[i], actual[i], 1e-6f);
        }
    }

    [Fact]
    public void WithoutPositionsOutputsArePermutationEquivariant()
    {
        // Per position, with no pooling: the output for a token is the same wherever it sits,
        // so shuffling the input shuffles the outputs with it (to float rounding: the JIT's
        // vectorised and scalar paths round differently when rows are not 16-byte aligned).
        // out("ba")[1] is the output for 'a' in slot 1 of "ba"; out("ab")[0] is 'a' in slot 0 of "ab".
        var rng = new Random(14);
        var e = new Embedding(10, 8, rng);
        var head = new Linear(8, 3, rng);

        using (GradMode.NoGrad())
        {
            var ab = TensorMath.MatMul(e.Forward([1, 2], 2), head.Weight);
            var ba = TensorMath.MatMul(e.Forward([2, 1], 2), head.Weight);

            EqualUpToRounding(ab.Data.AsSpan(0, 3).ToArray(), ba.Data.AsSpan(3, 3).ToArray());
            EqualUpToRounding(ab.Data.AsSpan(3, 3).ToArray(), ba.Data.AsSpan(0, 3).ToArray());
        }
    }

    [Fact]
    public void WithPositionsTheSameTokenProducesDifferentVectorsInDifferentSlots()
    {
        // The same 'a' with position 0's vector added versus position 1's: now the outputs differ.
        var rng = new Random(15);
        var e = new Embedding(10, 8, rng);
        var pos = new PositionalEmbedding(8, 8, rng);
        var head = new Linear(8, 3, rng);

        using (GradMode.NoGrad())
        {
            Tensor At(int[] ids) => TensorMath.MatMul(e.Forward(ids, 2) + pos.Forward(2), head.Weight);

            var aFirst = At([1, 2]).Data.AsSpan(0, 3).ToArray();   // 'a' in slot 0 of "ab"
            var aSecond = At([2, 1]).Data.AsSpan(3, 3).ToArray();  // 'a' in slot 1 of "ba"

            Assert.NotEqual(aFirst, aSecond);
        }
    }

    [Fact]
    public void MeanPoolingIsSymmetricEvenWithPositions()
    {
        // Honest limitation: a symmetric pooling such as the mean adds the same position vectors
        // whatever the order, so positions alone do not make a bag-of-tokens model order-aware.
        // They pay off once the model can read specific positions (attention, M5).
        var rng = new Random(16);
        var e = new Embedding(10, 8, rng);
        var pos = new PositionalEmbedding(8, 8, rng);

        using (GradMode.NoGrad())
        {
            var ab = (e.Forward([1, 2], 2) + pos.Forward(2)).Sum(0);
            var ba = (e.Forward([2, 1], 2) + pos.Forward(2)).Sum(0);

            EqualUpToRounding(ab.Data, ba.Data);
        }
    }
}
