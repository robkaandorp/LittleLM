using LittleLM.Core;

namespace LittleLM.Tests;

/// <summary>The autograd engine itself: graph bookkeeping, accumulation, NoGrad mode, hand-computed gradients.</summary>
public sealed class AutogradTests
{
    // ------------------------------------------------------------ the graph

    [Fact]
    public void LinearLayerMatchesHandComputedGradients()
    {
        // y = x·W + b with x = [1, 2], W = [[1, 2], [3, 4]], b = [0.5, −0.5]
        //   y = [1·1 + 2·3 + 0.5,  1·2 + 2·4 − 0.5] = [7.5, 9.5]
        // L = Σy  →  ∂L/∂x = row sums of W = [3, 7];  ∂L/∂W = xᵀ·[1, 1] = [[1, 1], [2, 2]];  ∂L/∂b = [1, 1]
        var x = Tensor.Of(1f, 2f).RequireGrad();
        var w = Tensor.FromRows([1f, 2f], [3f, 4f]).RequireGrad();
        var b = Tensor.Of(0.5f, -0.5f).RequireGrad();

        var y = TensorMath.AddToRows(TensorMath.MatMul(x, w), b);
        Assert.Equal(new float[] { 7.5f, 9.5f }, y.Data);

        y.Sum().Backward();

        Assert.Equal(new float[] { 3, 7 }, x.Grad!.Data);
        Assert.Equal(new float[] { 1, 1, 2, 2 }, w.Grad!.Data);
        Assert.Equal(new float[] { 1, 1 }, b.Grad!.Data);
    }

    [Fact]
    public void UsingATensorTwiceAccumulatesItsGradient()
    {
        // y = x·x at x = 3: dy/dx = 2x = 6. The two uses each contribute x = 3.
        var x = Tensor.Of(3f).RequireGrad();
        (x * x).Sum().Backward();
        Assert.Equal(new float[] { 6 }, x.Grad!.Data);

        // y = x + x: each use contributes 1, total 2.
        var z = Tensor.Of(5f).RequireGrad();
        (z + z).Sum().Backward();
        Assert.Equal(new float[] { 2 }, z.Grad!.Data);
    }

    [Fact]
    public void DiamondGraphSendsGradientDownBothPaths()
    {
        // a and b feed two branches that merge: y = (a + b) + (a·b) → ∂y/∂a = 1 + b, ∂y/∂b = 1 + a
        var a = Tensor.Of(2f).RequireGrad();
        var b = Tensor.Of(3f).RequireGrad();

        ((a + b) + (a * b)).Sum().Backward();

        Assert.Equal(new float[] { 4 }, a.Grad!.Data);   // 1 + 3
        Assert.Equal(new float[] { 3 }, b.Grad!.Data);   // 1 + 2
    }

    [Fact]
    public void OnlyInputsOnTheGradientPathGetGradients()
    {
        var x = Tensor.Of(1f, 2f).RequireGrad();
        var plain = Tensor.Of(10f, 20f);

        (x * plain).Sum().Backward();

        Assert.Equal(new float[] { 10, 20 }, x.Grad!.Data);
        Assert.Null(plain.Grad);
    }

    [Fact]
    public void NonScalarOutputIsSeededWithOnes()
    {
        // Backward on a non-scalar behaves as if the loss were its sum: Σ(2x) → gradient 2 everywhere.
        var x = Tensor.Of(1f, 2f, 3f).RequireGrad();
        (x * 2f).Backward();

        Assert.Equal(new float[] { 2, 2, 2 }, x.Grad!.Data);
    }

    [Fact]
    public void DeepChainDoesNotOverflowTheStack()
    {
        // Thousands of sequential operations: recursion would blow the call stack; the iterative
        // topological walk does not. (A 20-layer Transformer is nowhere near this deep, but the
        // point of iterative traversal is that depth is not a concern.)
        var x = Tensor.Of(1f).RequireGrad();
        var y = x;
        for (var i = 0; i < 20_000; i++)
        {
            y = y + 0.0001f;
        }

        y.Backward();

        Assert.Equal(new float[] { 1 }, x.Grad!.Data);
        Assert.True(y[0] > 2f);
    }

    // ------------------------------------------------------------ lifecycle

    [Fact]
    public void ZeroGradClearsAndSecondBackwardAccumulates()
    {
        var x = Tensor.Of(1f).RequireGrad();
        var y = x * 3f;

        y.Sum().Backward();
        Assert.Equal(new float[] { 3 }, x.Grad!.Data);

        y.Sum().Backward();           // like PyTorch, a second backward adds to the existing gradient
        Assert.Equal(new float[] { 6 }, x.Grad!.Data);

        x.ZeroGrad();
        Assert.Null(x.Grad);
    }

    [Fact]
    public void NoGradProducesUntrackedResults()
    {
        var x = Tensor.Of(1f, 2f).RequireGrad();
        var w = Tensor.FromRows([1f, 2f], [3f, 4f]).RequireGrad();

        Tensor y;
        using (GradMode.NoGrad())
        {
            Assert.False(GradMode.IsEnabled);
            y = TensorMath.MatMul(x, w);
        }

        Assert.True(GradMode.IsEnabled);
        Assert.False(y.RequiresGrad);
        Assert.Throws<InvalidOperationException>(() => y.Sum().Backward());
        Assert.Null(x.Grad);
    }

    [Fact]
    public void NoGradScopesNestAndRestore()
    {
        using (GradMode.NoGrad())
        {
            using (GradMode.NoGrad())
            {
                Assert.False(GradMode.IsEnabled);
            }

            Assert.False(GradMode.IsEnabled);
        }

        Assert.True(GradMode.IsEnabled);
    }

    [Fact]
    public void DetachSharesValuesButNotHistory()
    {
        var x = Tensor.Of(1f, 2f).RequireGrad();
        var y = x * 2f;
        var d = y.Detach();

        Assert.Equal(y.Data, d.Data);
        Assert.False(d.RequiresGrad);
        Assert.Throws<InvalidOperationException>(() => d.Sum().Backward());
    }

    [Fact]
    public void BackwardOnALeafWithoutAGraphThrows()
    {
        var leaf = Tensor.Of(1f).RequireGrad();

        Assert.Throws<InvalidOperationException>(() => leaf.Backward());
    }

    [Fact]
    public void BackwardOnAnUntrackedTensorThrows()
    {
        var plain = Tensor.Of(1f, 2f);

        Assert.Throws<InvalidOperationException>(() => plain.Sum().Backward());
    }

    // ------------------------------------------------------------ functions: known values

    [Fact]
    public void GeluIsNearIdentityForLargePositiveAndNearZeroForLargeNegative()
    {
        var y = Functions.Gelu(Tensor.Of(-10f, 0f, 10f));

        Assert.InRange(y[0], -0.001f, 0.001f);
        Assert.Equal(0f, y[1]);
        Assert.InRange(y[2], 9.99f, 10.01f);
    }

    [Fact]
    public void SigmoidRange()
    {
        var y = Functions.Sigmoid(Tensor.Of(-20f, 0f, 20f));

        Assert.InRange(y[0], 0f, 0.001f);
        Assert.Equal(0.5f, y[1]);
        Assert.InRange(y[2], 0.999f, 1f);
    }

    [Fact]
    public void LayerNormStandardisesEachRow()
    {
        var x = Tensor.FromRows([1f, 2f, 3f, 10f], [-5f, 0f, 5f, 100f]);
        var y = Functions.LayerNorm(x, Tensor.Ones(4), Tensor.Zeros(4));

        // With γ = 1 and β = 0 every output row has (approximately) mean 0 and variance 1.
        foreach (var mean in y.Mean(1).Data)
        {
            Assert.True(MathF.Abs(mean) < 1e-5f, $"row mean {mean}");
        }

        var variance = ((y * y).Sum(1) / 4f).Data;
        Assert.InRange(variance[0], 0.98f, 1.02f);
        Assert.InRange(variance[1], 0.98f, 1.02f);
    }

    [Fact]
    public void LayerNormAppliesGammaAndBeta()
    {
        var x = Tensor.Of(1f, 2f, 3f);
        var y = Functions.LayerNorm(x, Tensor.Of(2f, 2f, 2f), Tensor.Of(1f, 1f, 1f));

        var plain = Functions.LayerNorm(x, Tensor.Ones(3), Tensor.Zeros(3));
        Assert.Equal(plain.Data.Select(v => v * 2f + 1f).ToArray(), y.Data);
    }

    [Fact]
    public void CrossEntropyOfUniformLogitsIsLogVocab()
    {
        var loss = Functions.CrossEntropyLoss(Tensor.Zeros(1, 4), [2]);

        Assert.Equal(MathF.Log(4f), loss[0], 1e-5f);
    }

    [Fact]
    public void CrossEntropyGradientIsProbabilityMinusOneHot()
    {
        var logits = Tensor.Zeros(1, 2).RequireGrad();   // softmax = [0.5, 0.5]
        var loss = Functions.CrossEntropyLoss(logits, [0]);

        Assert.Equal(MathF.Log(2f), loss[0], 1e-5f);
        loss.Backward();

        Assert.Equal(new float[] { -0.5f, 0.5f }, logits.Grad!.Data);
    }

    [Fact]
    public void CrossEntropyAveragesOverRows()
    {
        // Two rows, identical predictions: the loss is the same, the gradient is halved.
        var logits = Tensor.Zeros(2, 2).RequireGrad();
        var loss = Functions.CrossEntropyLoss(logits, [0, 0]);

        Assert.Equal(MathF.Log(2f), loss[0], 1e-5f);
        loss.Backward();

        Assert.Equal(new float[] { -0.25f, 0.25f, -0.25f, 0.25f }, logits.Grad!.Data);
    }

    [Fact]
    public void CrossEntropyIsStableForExtremeLogits()
    {
        var loss = Functions.CrossEntropyLoss(Tensor.FromRows([1000f, -1000f], [-1000f, 1000f]), [0, 1]);

        Assert.False(float.IsNaN(loss[0]) || float.IsInfinity(loss[0]));
        Assert.True(loss[0] < 1e-3f);   // the correct token is predicted with overwhelming confidence
    }

    [Fact]
    public void CrossEntropyValidatesTargets()
    {
        Assert.Throws<ShapeException>(() => Functions.CrossEntropyLoss(Tensor.Zeros(2, 3), [0]));
        Assert.Throws<ShapeException>(() => Functions.CrossEntropyLoss(Tensor.Zeros(1, 3), [3]));
    }

    [Fact]
    public void SoftmaxGradientRowsSumToZero()
    {
        // Shift invariance: adding the same constant to every logit changes nothing, so the
        // gradient's components along that direction must cancel: Σ_i ∂L/∂x_i = 0.
        var x = Tensor.Random([3, 4], new Random(7), 2f).RequireGrad();
        var p = TensorMath.Softmax(x);
        TensorMath.MatMul(p, Tensor.Of(1f, -2f, 0.5f, 3f)).Sum().Backward();   // weight the columns, sum the rows

        foreach (var rowSum in x.Grad!.Sum(1).Data)
        {
            Assert.True(MathF.Abs(rowSum) < 1e-5f, $"row gradient sums to {rowSum}");
        }
    }

    [Fact]
    public void GradientFlowsThroughMatMulBatchTimesSharedMatrix()
    {
        // The shared matrix must collect gradient from every batch element.
        var x = Tensor.FromRows([1f, 0f], [0f, 1f], [1f, 1f], [2f, 3f]).Reshape(2, 2, 2).RequireGrad();
        var w = Tensor.FromRows([1f, 0f], [0f, 1f]).RequireGrad();   // identity: output == input

        var y = TensorMath.MatMul(x, w);
        y.Sum().Backward();

        Assert.Equal(x.Data, y.Data);
        Assert.Equal(new float[] { 1, 1, 1, 1, 1, 1, 1, 1 }, x.Grad!.Data);
        // ∂L/∂W is [k, n] like W. With L = Σ output, ∂L/∂W[i, j] = Σ over all rows of x's column i,
        // the same for every j: column sums of x are 1+0+1+2 = 4 and 0+1+1+3 = 5.
        Assert.Equal(new float[] { 4, 4, 5, 5 }, w.Grad!.Data);
    }
}
