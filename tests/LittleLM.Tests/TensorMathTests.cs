using LittleLM.Core;

namespace LittleLM.Tests;

/// <summary>Matrix multiplication, transposition and bias addition — each against numbers worked out by hand.</summary>
public sealed class TensorMathTests
{
    private static readonly Tensor A = Tensor.FromRows([1f, 2f, 3f], [4f, 5f, 6f]);       // 2×3
    private static readonly Tensor B = Tensor.FromRows([7f, 8f], [9f, 10f], [11f, 12f]); // 3×2

    //   A·B = [[1·7+2·9+3·11, 1·8+2·10+3·12],     = [[ 58,  64],
    //          [4·7+5·9+6·11, 4·8+5·10+6·12]]        [139, 154]]

    [Fact]
    public void MatMulTwoByThreeTimesThreeByTwo()
    {
        var c = TensorMath.MatMul(A, B);

        Assert.Equal(new[] { 2, 2 }, c.Shape.ToArray());
        Assert.Equal(new float[] { 58, 64, 139, 154 }, c.Data);
    }

    [Fact]
    public void MatMulIsNotCommutative()
    {
        // B·A is 3×3, a different shape altogether.
        var c = TensorMath.MatMul(B, A);

        Assert.Equal(new[] { 3, 3 }, c.Shape.ToArray());
        // Row 0 of B is [7, 8]: [7·1+8·4, 7·2+8·5, 7·3+8·6] = [39, 54, 69]
        Assert.Equal(new float[] { 39, 54, 69 }, c.Data.AsSpan(0, 3).ToArray());
    }

    [Fact]
    public void MatMulWithIdentityChangesNothing()
    {
        Assert.Equal(A.Data, TensorMath.MatMul(Tensor.Identity(2), A).Data);
        Assert.Equal(A.Data, TensorMath.MatMul(A, Tensor.Identity(3)).Data);
    }

    [Fact]
    public void MatMulDoesNotMutateInputs()
    {
        var aBefore = A.Clone();
        var bBefore = B.Clone();
        _ = TensorMath.MatMul(A, B);

        Assert.Equal(aBefore.Data, A.Data);
        Assert.Equal(bBefore.Data, B.Data);
    }

    [Fact]
    public void MatMulInnerDimensionsMustMatch()
    {
        var wrong = Tensor.FromRows([1f, 2f], [3f, 4f], [5f, 6f], [7f, 8f]);   // 4×2

        var ex = Assert.Throws<ShapeException>(() => TensorMath.MatMul(A, wrong));
        Assert.Contains("[2, 3]", ex.Message);
        Assert.Contains("[4, 2]", ex.Message);
    }

    [Fact]
    public void MatMulBatchDimensionsMustMatch()
    {
        var a = new Tensor(2, 2, 3);
        var b = new Tensor(3, 3, 2);

        Assert.Throws<ShapeException>(() => TensorMath.MatMul(a, b));
    }

    [Fact]
    public void MatMulBatchTimesSharedMatrixUsesItForEachBatch()
    {
        // A batch of two inputs times one weight matrix — the shape of every linear layer in a model.
        //   x[0] = [[1, 2], [3, 4]], x[1] = 2·x[0]; W = [[1, 0], [0, 0]] keeps the first column.
        var x = new Tensor([2, 2, 2], [1f, 2f, 3f, 4f, 2f, 4f, 6f, 8f]);
        var w = Tensor.FromRows([1f, 0f], [0f, 0f]);

        var r = TensorMath.MatMul(x, w);

        Assert.Equal(new[] { 2, 2, 2 }, r.Shape.ToArray());
        Assert.Equal(new float[] { 1, 0, 3, 0, 2, 0, 6, 0 }, r.Data);
    }

    [Fact]
    public void MatMulMatrixTimesVector()
    {
        // [[1, 2], [3, 4]] · [5, 6] = [1·5+2·6, 3·5+4·6] = [17, 39]
        var m = Tensor.FromRows([1f, 2f], [3f, 4f]);
        var v = Tensor.Of(5f, 6f);

        var r = TensorMath.MatMul(m, v);

        Assert.Equal(new[] { 2 }, r.Shape.ToArray());
        Assert.Equal(new float[] { 17, 39 }, r.Data);
    }

    [Fact]
    public void MatMulVectorTimesMatrix()
    {
        // [1, 2] · [[1, 2], [3, 4]] = [1·1+2·3, 1·2+2·4] = [7, 10]
        var v = Tensor.Of(1f, 2f);
        var m = Tensor.FromRows([1f, 2f], [3f, 4f]);

        var r = TensorMath.MatMul(v, m);

        Assert.Equal(new[] { 2 }, r.Shape.ToArray());
        Assert.Equal(new float[] { 7, 10 }, r.Data);
    }

    [Fact]
    public void MatMulBatchedTreatsLeadingDimensionAsIndependent()
    {
        // Two batches of 2×2, each multiplied (on the right) by the swap matrix, so columns are swapped.
        //   batch 0 = [[1, 2], [3, 4]]   →  [[2, 1], [4, 3]]
        //   batch 1 = [[5, 6], [7, 8]]   →  [[6, 5], [8, 7]]
        var a = new Tensor([2, 2, 2], [1f, 2f, 3f, 4f, 5f, 6f, 7f, 8f]);
        var b = Tensor.FromRows([0f, 1f], [1f, 0f]);

        var r = TensorMath.MatMul(a, b);

        Assert.Equal(new[] { 2, 2, 2 }, r.Shape.ToArray());
        Assert.Equal(new float[] { 2, 1, 4, 3, 6, 5, 8, 7 }, r.Data);
    }

    [Fact]
    public void DotOfTwoVectors()
    {
        Assert.Equal(new float[] { 32 }, TensorMath.Dot(Tensor.Of(1f, 2f, 3f), Tensor.Of(4f, 5f, 6f)).Data);
    }

    [Fact]
    public void TransposeSwapsRowsAndColumns()
    {
        var t = TensorMath.Transpose(A);

        Assert.Equal(new[] { 3, 2 }, t.Shape.ToArray());
        Assert.Equal(new float[] { 1, 4, 2, 5, 3, 6 }, t.Data);
        Assert.Equal(4f, t[0, 1]);
    }

    [Fact]
    public void TransposeTwiceIsIdentity()
    {
        Assert.Equal(A.Data, TensorMath.Transpose(TensorMath.Transpose(A)).Data);
    }

    [Fact]
    public void TransposeNeedsRankTwo()
    {
        Assert.Throws<ShapeException>(() => TensorMath.Transpose(Tensor.Of(1f, 2f)));
        Assert.Throws<ShapeException>(() => TensorMath.Transpose(new Tensor(2, 2, 2)));
    }

    [Fact]
    public void AddToRowsAddsTheSameVectorToEveryRow()
    {
        // [[1, 2], [3, 4]] + bias [10, 20] → [[11, 22], [13, 24]]
        var x = Tensor.FromRows([1f, 2f], [3f, 4f]);
        var bias = Tensor.Of(10f, 20f);

        var r = TensorMath.AddToRows(x, bias);

        Assert.Equal(new float[] { 11, 22, 13, 24 }, r.Data);
    }

    [Fact]
    public void AddToRowsWorksOnRankThree()
    {
        var x = new Tensor([2, 2, 3], [1f, 2f, 3f, 4f, 5f, 6f, 7f, 8f, 9f, 10f, 11f, 12f]);
        var bias = Tensor.Of(100f, 200f, 300f);

        var r = TensorMath.AddToRows(x, bias);

        Assert.Equal(new float[] { 101, 202, 303, 104, 205, 306, 107, 208, 309, 110, 211, 312 }, r.Data);
    }

    [Fact]
    public void AddToRowsRejectsWrongBiasShape()
    {
        var x = new Tensor(2, 3);

        Assert.Throws<ShapeException>(() => TensorMath.AddToRows(x, Tensor.Of(1f, 2f)));
        Assert.Throws<ShapeException>(() => TensorMath.AddToRows(x, new Tensor(1, 3)));
    }

    // ------------------------------------------------------------ general transpose and causal mask (M5)

    [Fact]
    public void TransposeSwapsTheChosenAxesOnly()
    {
        // T[b, i, j] = 100·b + 10·i + j, shape [2, 3, 4]. Swapping axes 0 and 2 gives shape [4, 3, 2]
        // with result[j, i, b] = T[b, i, j], e.g. result[3, 2, 1] = T[1, 2, 3] = 100 + 20 + 3 = 123.
        var t = new Tensor(2, 3, 4);
        for (var b = 0; b < 2; b++)
        {
            for (var i = 0; i < 3; i++)
            {
                for (var j = 0; j < 4; j++)
                {
                    t[b, i, j] = 100 * b + 10 * i + j;
                }
            }
        }

        var r = TensorMath.Transpose(t, 0, 2);

        Assert.Equal(new[] { 4, 3, 2 }, r.Shape.ToArray());
        Assert.Equal(123f, r[3, 2, 1]);
        Assert.Equal(1f, r[1, 0, 0]);
        Assert.Equal(112f, r[2, 1, 1]);   // T[1, 1, 2] = 100 + 10 + 2
    }

    [Fact]
    public void TransposeOfTwoAxesAgreesWithTheMatrixTranspose()
    {
        var r = TensorMath.Transpose(A, 0, 1);

        Assert.Equal(TensorMath.Transpose(A).Data, r.Data);
    }

    [Fact]
    public void TransposeLastTwoAxesIsWhatAttentionNeeds()
    {
        // [b, t, d] → [b, d, t]: value [b, t, d] moves to [b, d, t]. Row-major data 0..5 for [1, 2, 3].
        var t = new Tensor(1, 2, 3);
        for (var i = 0; i < 6; i++)
        {
            t.Data[i] = i;
        }

        var r = TensorMath.Transpose(t, 1, 2);

        Assert.Equal(new[] { 1, 3, 2 }, r.Shape.ToArray());
        Assert.Equal(new float[] { 0, 3, 1, 4, 2, 5 }, r.Data);
    }

    [Fact]
    public void TransposeRejectsBadAxes()
    {
        var t = new Tensor(2, 3, 4);

        Assert.Throws<ShapeException>(() => TensorMath.Transpose(t, 0, 0));
        Assert.Throws<ShapeException>(() => TensorMath.Transpose(t, 1, 3));
        Assert.Throws<ShapeException>(() => TensorMath.Transpose(t, -1, 0));
    }

    [Fact]
    public void CausalMaskKeepsTheLowerTriangleAndBlanksTheRest()
    {
        // A [3, 3] and a batched [2, 2, 2]: every entry with key > query becomes −∞, all others are kept.
        var s = Tensor.FromRows([1f, 2f, 3f], [4f, 5f, 6f], [7f, 8f, 9f]);

        var m = TensorMath.ApplyCausalMask(s);

        Assert.Equal(new[] { 1f, float.NegativeInfinity, float.NegativeInfinity, 4f, 5f, float.NegativeInfinity, 7f, 8f, 9f }, m.Data);

        var batched = new Tensor(2, 2, 2);
        batched.Data.AsSpan().Fill(1f);
        batched[1, 0, 1] = 7f;   // a masked entry: must be blanked whatever its value
        var bm = TensorMath.ApplyCausalMask(batched);
        Assert.Equal(new float[] { 1f, float.NegativeInfinity, 1f, 1f }, bm.Data.AsSpan(0, 4).ToArray());
        Assert.Equal(new float[] { 1f, float.NegativeInfinity, 1f, 1f }, bm.Data.AsSpan(4, 4).ToArray());
    }

    [Fact]
    public void CausalMaskRejectsNonSquareScores()
    {
        Assert.Throws<ShapeException>(() => TensorMath.ApplyCausalMask(new Tensor(2, 3)));
        Assert.Throws<ShapeException>(() => TensorMath.ApplyCausalMask(Tensor.Of(1f)));
    }

    [Fact]
    public void MaskedEntriesGetNoGradientAndKeptEntriesPassTheirsThrough()
    {
        var s = Tensor.FromRows([1f, 2f, 3f], [4f, 5f, 6f], [7f, 8f, 9f]).RequireGrad();

        TensorMath.ApplyCausalMask(s).Backward();   // loss = sum of the (finite) entries

        Assert.Equal(new float[] { 1f, 0f, 0f, 1f, 1f, 0f, 1f, 1f, 1f }, s.Grad!.Data);
    }
}
