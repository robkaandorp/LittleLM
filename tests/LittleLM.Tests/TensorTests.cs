using LittleLM.Core;

namespace LittleLM.Tests;

/// <summary>Construction, indexing, shapes, elementwise operations and reductions of <see cref="Tensor"/>.</summary>
public sealed class TensorTests
{
    // ------------------------------------------------------------ construction & indexing

    [Fact]
    public void NewTensorIsZeroFilledWithGivenShape()
    {
        var t = new Tensor(2, 3);

        Assert.Equal(new[] { 2, 3 }, t.Shape.ToArray());
        Assert.Equal(6, t.Length);
        Assert.Equal(2, t.Rank);
        Assert.All(t.Data, x => Assert.Equal(0f, x));
    }

    [Fact]
    public void DataIsRowMajor_LastIndexVariesFastest()
    {
        // For shape [2, 3], element [1, 0] is the 4th element: 1*3 + 0 = 3.
        var t = new Tensor(2, 3);
        t[1, 0] = 42f;

        Assert.Equal(42f, t.Data[3]);
        Assert.Equal(0f, t.Data[2]);
    }

    [Fact]
    public void StridesWorkForRankThree()
    {
        // Shape [2, 3, 4]: strides are [12, 4, 1], so [1, 2, 3] → 12 + 8 + 3 = 23.
        var t = new Tensor(2, 3, 4);
        t[1, 2, 3] = 7f;

        Assert.Equal(7f, t.Data[23]);
    }

    [Fact]
    public void FromRowsBuildsTheMatrixAsWritten()
    {
        var t = Tensor.FromRows([1f, 2f], [3f, 4f], [5f, 6f]);

        Assert.Equal(new[] { 3, 2 }, t.Shape.ToArray());
        Assert.Equal(new float[] { 1, 2, 3, 4, 5, 6 }, t.Data);
        Assert.Equal(6f, t[2, 1]);
    }

    [Fact]
    public void IdentityHasOnesOnTheDiagonal()
    {
        var eye = Tensor.Identity(3);

        Assert.Equal(1f, eye[0, 0]);
        Assert.Equal(1f, eye[1, 1]);
        Assert.Equal(0f, eye[0, 2]);
        Assert.Equal(0f, eye[2, 0]);
    }

    [Fact]
    public void WrappingChecksDataLengthAgainstShape()
    {
        Assert.Throws<ShapeException>(() => new Tensor([2, 3], new float[5]));
    }

    [Theory]
    [InlineData(0)]
    [InlineData(-1)]
    public void DimensionsMustBePositive(int bad)
    {
        Assert.Throws<ShapeException>(() => new Tensor(2, bad));
    }

    [Fact]
    public void IndexOutOfRangeIsAShapeError()
    {
        var t = new Tensor(2, 3);

        Assert.Throws<ShapeException>(() => t[1, 3]);
        Assert.Throws<ShapeException>(() => t[2, 0]);
    }

    [Fact]
    public void WrongNumberOfIndicesIsAShapeError()
    {
        var t = new Tensor(2, 3);

        Assert.Throws<ShapeException>(() => t[1]);
        Assert.Throws<ShapeException>(() => t[0, 0, 0]);
    }

    // ------------------------------------------------------------ shape operations

    [Fact]
    public void ReshapeKeepsDataInRowMajorOrder()
    {
        var t = Tensor.FromRows([1f, 2f, 3f], [4f, 5f, 6f]);   // 2×3
        var r = t.Reshape(3, 2);

        Assert.Equal(new[] { 3, 2 }, r.Shape.ToArray());
        Assert.Equal(new float[] { 1, 2, 3, 4, 5, 6 }, r.Data);   // same flat order
        Assert.Equal(4f, r[1, 1]);                                 // 1*2 + 1 = 3 → value 4
    }

    [Fact]
    public void ReshapeSharesStorageWithTheOriginal()
    {
        // Documented behaviour: Reshape is a view. Mutating one mutates the other.
        var t = new Tensor(2, 3);
        var r = t.Reshape(6);
        r[3] = 9f;

        Assert.Equal(9f, t[1, 0]);
    }

    [Fact]
    public void ReshapeRejectsDifferentElementCount()
    {
        var t = new Tensor(2, 3);

        Assert.Throws<ShapeException>(() => t.Reshape(4, 2));
    }

    [Fact]
    public void CloneIsIndependent()
    {
        var t = Tensor.Of(1f, 2f);
        var c = t.Clone();
        c[0] = 99f;

        Assert.Equal(1f, t[0]);
        Assert.Equal(99f, c[0]);
    }

    // ------------------------------------------------------------ elementwise operations

    [Fact]
    public void AddSubtractMultiplyDivideAreElementwise()
    {
        var a = Tensor.FromRows([1f, 2f], [3f, 4f]);
        var b = Tensor.FromRows([10f, 20f], [30f, 40f]);

        Assert.Equal(new float[] { 11, 22, 33, 44 }, (a + b).Data);
        Assert.Equal(new float[] { 9, 18, 27, 36 }, (b - a).Data);
        Assert.Equal(new float[] { 10, 40, 90, 160 }, (a * b).Data);   // Hadamard, NOT matrix product
        Assert.Equal(new float[] { 10, 10, 10, 10 }, (b / a).Data);
    }

    [Fact]
    public void NegAndScalars()
    {
        var a = Tensor.Of(1f, -2f);

        Assert.Equal(new float[] { -1, 2 }, (-a).Data);
        Assert.Equal(new float[] { 2, -1 }, (a + 1f).Data);
        Assert.Equal(new float[] { 3, -6 }, (a * 3f).Data);
        Assert.Equal(new float[] { 3, -6 }, (3f * a).Data);
    }

    [Fact]
    public void ElementwiseOpsRequireIdenticalShapes()
    {
        var a = new Tensor(2, 3);
        var b = new Tensor(3, 2);

        Assert.Throws<ShapeException>(() => a.Add(b));
        Assert.Throws<ShapeException>(() => a.Sub(b));
        Assert.Throws<ShapeException>(() => a.Mul(b));
        Assert.Throws<ShapeException>(() => a.Div(b));
    }

    [Fact]
    public void ElementwiseOpsDoNotMutateTheirInputs()
    {
        var a = Tensor.Of(1f, 1f);
        var b = Tensor.Of(2f, 2f);
        _ = a + b;

        Assert.Equal(new float[] { 1, 1 }, a.Data);
        Assert.Equal(new float[] { 2, 2 }, b.Data);
    }

    // ------------------------------------------------------------ reductions

    private static readonly Tensor M = Tensor.FromRows([1f, 2f, 3f], [4f, 5f, 6f]);   // 2×3

    [Fact]
    public void SumAndMeanOfEverything()
    {
        Assert.Equal(new float[] { 21 }, M.Sum().Data);
        Assert.Equal(new float[] { 3.5f }, M.Mean().Data);
        Assert.Equal(new float[] { 6 }, M.Max().Data);
        Assert.Equal(new float[] { 1 }, M.Min().Data);
    }

    [Fact]
    public void SumAlongAxisZeroCollapsesRows()
    {
        // Column sums: [1+4, 2+5, 3+6]
        var s = M.Sum(0);

        Assert.Equal(new[] { 3 }, s.Shape.ToArray());
        Assert.Equal(new float[] { 5, 7, 9 }, s.Data);
    }

    [Fact]
    public void SumAlongAxisOneCollapsesColumns()
    {
        // Row sums: [1+2+3, 4+5+6]
        var s = M.Sum(1);

        Assert.Equal(new[] { 2 }, s.Shape.ToArray());
        Assert.Equal(new float[] { 6, 15 }, s.Data);
    }

    [Fact]
    public void KeepDimsKeepsASingletonAxis()
    {
        var s = M.Sum(1, keepDims: true);

        Assert.Equal(new[] { 2, 1 }, s.Shape.ToArray());
        Assert.Equal(new float[] { 6, 15 }, s.Data);

        var s0 = M.Sum(0, keepDims: true);
        Assert.Equal(new[] { 1, 3 }, s0.Shape.ToArray());
        Assert.Equal(new float[] { 5, 7, 9 }, s0.Data);
    }

    [Fact]
    public void MeanMaxAlongAxes()
    {
        Assert.Equal(new float[] { 2, 5 }, M.Mean(1).Data);          // 6/3, 15/3
        Assert.Equal(new float[] { 2.5f, 3.5f, 4.5f }, M.Mean(0).Data);
        Assert.Equal(new float[] { 4, 5, 6 }, M.Max(0).Data);
        Assert.Equal(new float[] { 3, 6 }, M.Max(1).Data);
    }

    [Fact]
    public void ReductionsOnRankThree()
    {
        // Shape [2, 2, 2] holding 1..8:
        //   batch 0 = [[1, 2], [3, 4]],  batch 1 = [[5, 6], [7, 8]]
        var t = new Tensor(2, 2, 2);
        for (var i = 0; i < 8; i++)
        {
            t.Data[i] = i + 1;
        }

        Assert.Equal(new float[] { 4, 6, 12, 14 }, t.Sum(1).Data);              // over rows within a batch
        Assert.Equal(new float[] { 6, 8, 10, 12 }, t.Sum(0).Data);              // over batches
        Assert.Equal(new[] { 2, 2, 1 }, t.Sum(2, keepDims: true).Shape.ToArray());
        Assert.Equal(new float[] { 3, 7, 11, 15 }, t.Sum(2, keepDims: true).Data);
    }

    [Fact]
    public void AxisOutOfRangeIsAShapeError()
    {
        Assert.Throws<ShapeException>(() => M.Sum(2));
        Assert.Throws<ShapeException>(() => M.Sum(-2));
    }

    // ------------------------------------------------------------ formatting

    [Fact]
    public void FormatShapeAndTensor()
    {
        Assert.Equal("[2, 3]", Format.Shape(new[] { 2, 3 }));
        Assert.Equal("[[1, 2], [3, 4]]", Tensor.FromRows([1f, 2f], [3f, 4f]).ToString());
        Assert.Equal("Tensor[2, 3]", new Tensor(2, 3).Describe());
    }
}
