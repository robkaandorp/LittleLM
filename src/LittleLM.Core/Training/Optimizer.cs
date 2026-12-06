namespace LittleLM.Core;

/// <summary>
/// Base class for optimisers. An optimiser holds the parameters, zeroes their gradients and takes
/// a step along them.
/// </summary>
public abstract class Optimizer
{
    protected Optimizer(IEnumerable<Tensor> parameters)
    {
        Parameters = parameters.ToList();
        foreach (var p in Parameters)
        {
            if (!p.RequiresGrad)
            {
                throw new ArgumentException("Optimizer parameters must have RequireGrad() set.");
            }
        }
    }

    public IReadOnlyList<Tensor> Parameters { get; }

    /// <summary>Clears every parameter's gradient. Call before each backward pass.</summary>
    public virtual void ZeroGrad()
    {
        foreach (var p in Parameters)
        {
            p.ZeroGrad();
        }
    }

    /// <summary>Updates every parameter from its gradient. Call after <c>Backward()</c>.</summary>
    public abstract void Step();
}

/// <summary>
/// Stochastic gradient descent: <c>θ ← θ − lr·∇L</c>. The oldest and simplest optimiser.
/// </summary>
public sealed class Sgd : Optimizer
{
    public Sgd(IEnumerable<Tensor> parameters, float learningRate) : base(parameters)
    {
        LearningRate = learningRate;
    }

    public float LearningRate { get; }

    public override void Step()
    {
        foreach (var p in Parameters)
        {
            if (p.Grad is null)
            {
                throw new InvalidOperationException(
                    $"A parameter has no gradient at Step(); it is not used by the loss, or ZeroGrad/Backward were not run.");
            }

            var g = p.Grad.Data;
            var d = p.Data;
            for (var i = 0; i < d.Length; i++)
            {
                d[i] -= LearningRate * g[i];
            }
        }
    }
}
