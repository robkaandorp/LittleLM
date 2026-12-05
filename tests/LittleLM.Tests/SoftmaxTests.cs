using LittleLM.Core;

namespace LittleLM.Tests;

/// <summary>The softmax: probabilities that sum to one, and stability in the face of large numbers.</summary>
public sealed class SoftmaxTests
{
    private const float Epsilon = 1e-6f;

    [Fact]
    public void EqualInputsGiveEqualProbabilities()
    {
        var p = TensorMath.Softmax(Tensor.Of(1f, 1f, 1f, 1f));

        Assert.Equal(new float[] { 0.25f, 0.25f, 0.25f, 0.25f }, p.Data);
    }

    [Fact]
    public void KnownValues()
    {
        // softmax([0, ln 2]) = [1/(1+2), 2/(1+2)] = [1/3, 2/3]
        var p = TensorMath.Softmax(Tensor.Of(0f, MathF.Log(2f)));

        Assert.Equal(1f / 3f, p[0], Epsilon);
        Assert.Equal(2f / 3f, p[1], Epsilon);
    }

    [Fact]
    public void EveryRowSumsToOne()
    {
        var x = Tensor.FromRows([0.3f, -1.2f, 2.5f, 0.1f], [10f, 10f, 10f, 10f], [-4f, 0f, 4f, 8f]);
        var p = TensorMath.Softmax(x);

        var rowSums = TensorMath.MatMul(p, Tensor.Filled(1f, 4)).Data;   // sum of each row
        Assert.Equal(3, rowSums.Length);
        foreach (var s in rowSums)
        {
            Assert.Equal(1f, s, Epsilon);
        }
    }

    [Fact]
    public void LargerLogitsGetLargerProbability()
    {
        var p = TensorMath.Softmax(Tensor.Of(1f, 2f, 3f, 4f));

        Assert.True(p[0] < p[1]);
        Assert.True(p[1] < p[2]);
        Assert.True(p[2] < p[3]);
    }

    [Fact]
    public void IsStableForVeryLargeLogits()
    {
        // exp(1000) overflows float; a naive softmax would produce NaN. Stable: all equal → ⅓ each.
        var p = TensorMath.Softmax(Tensor.Of(1000f, 1000f, 1000f));

        Assert.Equal(new float[] { 1f / 3f, 1f / 3f, 1f / 3f }, p.Data);
        Assert.All(p.Data, v => Assert.False(float.IsNaN(v) || float.IsInfinity(v)));
    }

    [Fact]
    public void IsStableForVeryNegativeLogits()
    {
        var p = TensorMath.Softmax(Tensor.Of(-1000f, -1000f));

        Assert.Equal(new float[] { 0.5f, 0.5f }, p.Data);
    }

    [Fact]
    public void IsShiftInvariant()
    {
        // softmax(x + c) == softmax(x): adding a constant to every logit changes nothing.
        var x = Tensor.Of(0.5f, -0.5f, 2f);
        var shifted = TensorMath.Softmax(x + 123f);
        var plain = TensorMath.Softmax(x);

        for (var i = 0; i < 3; i++)
        {
            Assert.Equal(plain[i], shifted[i], Epsilon);
        }
    }

    [Fact]
    public void RowsAreIndependent()
    {
        // Changing row 1 must not change the probabilities of row 0.
        var a = TensorMath.Softmax(Tensor.FromRows([1f, 2f, 3f], [0f, 0f, 0f]));
        var b = TensorMath.Softmax(Tensor.FromRows([1f, 2f, 3f], [100f, -100f, 0f]));

        Assert.Equal(a.Data.AsSpan(0, 3).ToArray(), b.Data.AsSpan(0, 3).ToArray());
        Assert.NotEqual(a.Data.AsSpan(3, 3).ToArray(), b.Data.AsSpan(3, 3).ToArray());
    }

    [Fact]
    public void PreservesShapeAndDoesNotMutateInput()
    {
        var x = Tensor.FromRows([1f, 2f], [3f, 4f]);
        var before = x.Clone();
        var p = TensorMath.Softmax(x);

        Assert.Equal(new[] { 2, 2 }, p.Shape.ToArray());
        Assert.Equal(before.Data, x.Data);
        Assert.All(p.Data, v => Assert.True(v is > 0f and < 1f));
    }

    [Fact]
    public void AlmostOneHotForADominantLogit()
    {
        var p = TensorMath.Softmax(Tensor.Of(0f, 0f, 20f));

        Assert.True(p[2] > 1f - Epsilon);
        Assert.True(p[0] < Epsilon);
        Assert.True(p[1] < Epsilon);
    }
}
