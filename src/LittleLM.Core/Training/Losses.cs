namespace LittleLM.Core;

/// <summary>Loss functions: a single number measuring how wrong the model is. Lower is better.</summary>
public static class Losses
{
    /// <summary>
    /// Mean squared error: the mean of <c>(prediction − target)²</c> over all elements.
    /// The classic loss for regression; its gradient <c>2·(pred − target)/N</c> is gentle near the optimum.
    /// </summary>
    public static Tensor MeanSquaredError(Tensor prediction, Tensor target)
    {
        var diff = prediction - target;
        return (diff * diff).Mean();
    }

    /// <summary>
    /// Mean absolute error: the mean of <c>|prediction − target|</c>. Less sensitive to outliers than MSE.
    /// |d| = max(d, 0) + max(−d, 0) is built from the two ReLUs we already have.
    /// </summary>
    public static Tensor MeanAbsoluteError(Tensor prediction, Tensor target)
    {
        var diff = prediction - target;
        return (Functions.Relu(diff) + Functions.Relu(diff * -1f)).Mean();
    }
}
