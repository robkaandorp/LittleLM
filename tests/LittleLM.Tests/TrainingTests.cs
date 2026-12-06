using LittleLM.Core;

namespace LittleLM.Tests;

/// <summary>Learning: SGD, losses, and the two behavioural facts from §2 of the design document.</summary>
public sealed class TrainingTests
{
    private static readonly Tensor XorX = Tensor.FromRows([0f, 0f], [0f, 1f], [1f, 0f], [1f, 1f]);
    private static readonly Tensor XorY = Tensor.FromRows([0f], [1f], [1f], [0f]);

    // ------------------------------------------------------------ SGD

    [Fact]
    public void SgdMovesParametersAgainstTheirGradients()
    {
        var w = Tensor.Of(1f, 2f, 3f).RequireGrad();
        var opt = new Sgd([w], learningRate: 0.1f);
        (w * Tensor.Of(10f, 0f, -10f)).Sum().Backward();   // gradient = [10, 0, −10]

        opt.Step();

        Assert.Equal(new float[] { 0f, 2f, 4f }, w.Data);   // 1 − 0.1·10, 2 − 0, 3 − 0.1·(−10)
    }

    [Fact]
    public void SgdZeroGradClearsGradients()
    {
        var w = Tensor.Of(1f).RequireGrad();
        var opt = new Sgd([w], 0.1f);
        (w * 3f).Sum().Backward();
        Assert.NotNull(w.Grad);

        opt.ZeroGrad();

        Assert.Null(w.Grad);
    }

    [Fact]
    public void SgdStepWithoutGradientThrows()
    {
        var w = Tensor.Of(1f).RequireGrad();
        Assert.Throws<InvalidOperationException>(() => new Sgd([w], 0.1f).Step());
    }

    [Fact]
    public void OptimizerRejectsUntrackedParameters()
    {
        Assert.Throws<ArgumentException>(() => new Sgd([Tensor.Of(1f)], 0.1f));
    }

    // ------------------------------------------------------------ losses

    [Fact]
    public void MeanSquaredErrorHandValue()
    {
        var mse = Losses.MeanSquaredError(Tensor.Of(1f, 3f), Tensor.Of(0f, 1f));   // (1 + 4) / 2

        Assert.Equal(2.5f, mse[0]);
    }

    [Fact]
    public void MeanAbsoluteErrorHandValue()
    {
        var mae = Losses.MeanAbsoluteError(Tensor.Of(1f, 3f), Tensor.Of(0f, 1f));   // (1 + 2) / 2

        Assert.Equal(1.5f, mae[0]);
    }

    [Fact] public void MseGradient() => GradientCheck.Check(a => Losses.MeanSquaredError(a[0], a[1]), GradientCheck.Random([3, 2], 1), GradientCheck.Random([3, 2], 2));

    [Fact] public void MaeGradient() => GradientCheck.Check(a => Losses.MeanAbsoluteError(a[0] + 0.5f, a[1]), GradientCheck.Random([3, 2], 1), GradientCheck.Random([3, 2], 2));

    [Fact]
    public void MseIsZeroForPerfectPrediction()
    {
        var t = Tensor.Of(1f, 2f);
        Assert.Equal(0f, Losses.MeanSquaredError(t, t)[0]);
    }

    // ------------------------------------------------------------ XOR: the point of the hidden layer

    [Fact]
    public void MlpLearnsXorQuickly()
    {
        var mlp = new Mlp(2, 8, 1, new Random(7), Functions.Relu);
        var opt = new Sgd(mlp.Parameters(), 0.1f);

        var losses = Train.Fit(mlp, XorX, XorY, Losses.MeanSquaredError, opt, steps: 3000);

        var firstUseful = Array.FindIndex(losses, l => l < 0.001f);
        Assert.True(firstUseful is >= 0 and < 5000, $"loss < 1% only reached at step {firstUseful}; final {losses[^1]}");

        var prediction = mlp.ForwardNoGrad(XorX);
        foreach (var (p, expected) in prediction.Data.Zip(XorY.Data))
        {
            Assert.InRange(MathF.Abs(p - expected), 0f, 0.01f);   // < 1% error
        }
    }

    [Fact]
    public void XorIsUnlearnableWithoutTheNonLinearity()
    {
        // With an identity "activation" the two linear layers collapse into one linear map
        // (§2.2): y = w₁x₁ + w₂x₂ + b. XOR is not linearly separable, so the best such map
        // predicts a constant ½ everywhere, with MSE ¼. No amount of training can get below it.
        var linearOnly = new Mlp(2, 8, 1, new Random(7), static x => x * 1f);
        var opt = new Sgd(linearOnly.Parameters(), 0.1f);

        var losses = Train.Fit(linearOnly, XorX, XorY, Losses.MeanSquaredError, opt, steps: 2000);

        Assert.True(losses[^1] > 0.2f, $"a linear model reached MSE {losses[^1]}, below the theoretical minimum of 0.25");
        Assert.True(losses[^1] < losses[0], "the linear model should at least converge to its optimum (constant ½)");
    }

    [Fact]
    public void TwoLinearLayersWithAnIdentityBetweenThemEqualOneLinearLayer()
    {
        // The algebra behind the test above, checked directly: (x·W₁)·W₂ = x·(W₁·W₂).
        var w1 = Tensor.FromRows([1f, 2f], [3f, 4f]);
        var w2 = Tensor.FromRows([0f, 1f], [1f, 0f]);
        var x = Tensor.Of(5f, -1f);

        var two = TensorMath.MatMul(TensorMath.MatMul(x, w1), w2);
        var one = TensorMath.MatMul(x, TensorMath.MatMul(w1, w2));

        Assert.Equal(one.Data, two.Data);
    }

    // ------------------------------------------------------------ regression

    [Fact]
    public void MlpFitsASineCurve()
    {
        var xs = new float[41];
        for (var i = 0; i < xs.Length; i++)
        {
            xs[i] = -3f + 6f * i / (xs.Length - 1);
        }

        var x = new Tensor([41, 1], xs);
        var y = new Tensor([41, 1], xs.Select(MathF.Sin).ToArray());

        var mlp = new Mlp(1, 16, 1, new Random(8), Functions.Tanh, Init.Xavier);
        var opt = new Sgd(mlp.Parameters(), 0.05f);

        var losses = Train.Fit(mlp, x, y, Losses.MeanSquaredError, opt, steps: 2000);

        Assert.True(losses[^1] < 0.01f, $"final MSE {losses[^1]}");
        Assert.True(losses[^1] < losses[0] / 100f, "loss must fall by two orders of magnitude");
    }

    [Fact]
    public void LossDecreasesSmoothly()
    {
        // Averages over windows of steps should be monotone: the curve goes down and stays down.
        var mlp = new Mlp(2, 8, 1, new Random(7), Functions.Relu);
        var opt = new Sgd(mlp.Parameters(), 0.1f);

        var losses = Train.Fit(mlp, XorX, XorY, Losses.MeanSquaredError, opt, steps: 600);

        float Window(int from) => losses.Skip(from).Take(100).Average();

        Assert.True(Window(100) < Window(0));
        Assert.True(Window(500) < Window(100));
        Assert.False(mlp.HasNonFiniteParameters());
    }
}
