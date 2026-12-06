using LittleLM.Core;

namespace LittleLM.Tests;

/// <summary>Layers as objects: initialisation, shapes, parameter counts and gradients.</summary>
public sealed class LayerTests
{
    // ------------------------------------------------------------ initialisation

    [Fact]
    public void NormalHasTheRequestedMeanAndSpread()
    {
        var t = Init.Normal([400, 250], new Random(1), 0.5f);

        var mean = t.Sum()[0] / t.Length;
        var variance = ((t * t).Sum()[0] / t.Length) - mean * mean;

        Assert.True(MathF.Abs(mean) < 0.02f, $"mean {mean}");
        Assert.InRange(MathF.Sqrt(variance), 0.45f, 0.55f);
    }

    [Fact]
    public void XavierAndKaimingScales()
    {
        var xavier = Init.Xavier(100, 200, new Random(2));
        var kaiming = Init.Kaiming(100, 200, new Random(2));

        static float Std(Tensor t)
        {
            var m = t.Sum()[0] / t.Length;
            return MathF.Sqrt((t * t).Sum()[0] / t.Length - m * m);
        }

        // Xavier: √(2/(100+200)) ≈ 0.0816; Kaiming: √(2/100) ≈ 0.1414
        Assert.InRange(Std(xavier), 0.075f, 0.088f);
        Assert.InRange(Std(kaiming), 0.130f, 0.153f);
    }

    // ------------------------------------------------------------ Linear

    [Fact]
    public void LinearComputesXWPlusB()
    {
        var linear = new Linear(2, 2, new Random(3));
        new float[] { 1f, 2f, 3f, 4f }.CopyTo(linear.Weight.Data);
        new float[] { 0.5f, -0.5f }.CopyTo(linear.Bias.Data);

        var x = Tensor.Of(1f, 2f);

        // [1, 2]·[[1, 2], [3, 4]] + [0.5, −0.5] = [7.5, 9.5]
        Assert.Equal(new float[] { 7.5f, 9.5f }, linear.Forward(x).Data);
    }

    [Fact]
    public void LinearSharesWeightsAcrossABatch()
    {
        var linear = new Linear(2, 1, new Random(3));
        new float[] { 1f, -1f }.CopyTo(linear.Weight.Data);
        new float[] { 10f }.CopyTo(linear.Bias.Data);

        var x = Tensor.FromRows([1f, 2f], [3f, 3f], [5f, 1f]);

        Assert.Equal(new float[] { 9, 10, 14 }, linear.Forward(x).Data);
    }

    [Fact]
    public void LinearWorksOnRankThreeInput()
    {
        var linear = new Linear(3, 2, new Random(3));

        var y = linear.Forward(new Tensor(2, 4, 3));

        Assert.Equal(new[] { 2, 4, 2 }, y.Shape.ToArray());
    }

    [Fact]
    public void LinearRejectsWrongFeatureCount()
    {
        var linear = new Linear(2, 1, new Random(3));

        Assert.Throws<ShapeException>(() => linear.Forward(new Tensor(4, 5)));
    }

    [Fact]
    public void LinearParametersRequireGradAndCount()
    {
        var linear = new Linear(3, 5, new Random(3));

        Assert.Equal(2, linear.Parameters().Count);
        Assert.All(linear.Parameters(), p => Assert.True(p.RequiresGrad));
        Assert.Equal(3 * 5 + 5, linear.ParameterCount());
    }

    [Fact]
    public void ForwardNoGradDoesNotRecord()
    {
        var linear = new Linear(2, 1, new Random(3));

        var y = linear.ForwardNoGrad(Tensor.Of(1f, 2f));

        Assert.False(y.RequiresGrad);
    }

    // ------------------------------------------------------------ Mlp

    [Fact]
    public void MlpParameterCountIsTheSumOfItsLayers()
    {
        var mlp = new Mlp(2, 8, 1, new Random(4));

        Assert.Equal((2 * 8 + 8) + (8 * 1 + 1), mlp.ParameterCount());
        Assert.Equal(4, mlp.Parameters().Count);
    }

    [Fact]
    public void MlpForwardShape()
    {
        var mlp = new Mlp(3, 7, 2, new Random(4));

        Assert.Equal(new[] { 5, 2 }, mlp.Forward(new Tensor(5, 3)).Shape.ToArray());
        Assert.Equal(new[] { 2, 5, 2 }, mlp.Forward(new Tensor(2, 5, 3)).Shape.ToArray());
    }

    [Fact]
    public void MlpGradientCheck()
    {
        var mlp = new Mlp(3, 4, 2, new Random(5), Functions.Tanh, Init.Xavier);
        var x = GradientCheck.Random([4, 3], 6);

        GradientCheck.Check(_ => mlp.Forward(x), mlp.Parameters().ToArray());
    }

    [Fact]
    public void MlpGradientReachesEveryParameter()
    {
        var mlp = new Mlp(2, 3, 1, new Random(5));
        var loss = Losses.MeanSquaredError(mlp.Forward(Tensor.Of(1f, 1f)), Tensor.Of(0.5f));
        loss.Backward();

        foreach (var p in mlp.Parameters())
        {
            Assert.NotNull(p.Grad);
            Assert.Contains(p.Grad.Data, g => g != 0f);   // each parameter actually influenced the loss
        }
    }
}
