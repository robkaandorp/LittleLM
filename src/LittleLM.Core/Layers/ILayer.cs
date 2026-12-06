using System.Runtime.CompilerServices;

namespace LittleLM.Core;

/// <summary>Anything with trainable parameters: a layer, an embedding table, a whole model.</summary>
public interface IParameterized
{
    /// <summary>The trainable tensors. Each one has <c>RequiresGrad</c> set and receives a gradient.</summary>
    IReadOnlyList<Tensor> Parameters();
}

/// <summary>A layer: a differentiable function from one tensor to another, with trainable parameters.</summary>
public interface ILayer : IParameterized
{
    /// <summary>Applies the layer to a batch of inputs.</summary>
    Tensor Forward(Tensor x);
}

/// <summary>Helpers for working with layers and their parameters.</summary>
public static class LayerExtensions
{
    /// <summary>Total number of trainable scalars — what "the model has N parameters" means.</summary>
    public static int ParameterCount(this IParameterized layer) => layer.Parameters().Sum(p => p.Length);

    /// <summary>Clears every parameter's gradient, as an optimiser does after each update.</summary>
    public static void ZeroGrad(this IParameterized layer)
    {
        foreach (var p in layer.Parameters())
        {
            p.ZeroGrad();
        }
    }

    /// <summary>
    /// Runs the forward pass without recording a graph. Call via <c>using (GradMode.NoGrad())</c>
    /// instead if the call spans several layers; this is the one-liner for a single call.
    /// </summary>
    public static Tensor ForwardNoGrad(this ILayer layer, Tensor x)
    {
        using var _ = GradMode.NoGrad();
        return layer.Forward(x);
    }

    /// <summary>True if any parameter has a NaN or infinite value or gradient — a training step gone wrong.</summary>
    public static bool HasNonFiniteParameters(this IParameterized layer) =>
        layer.Parameters().Any(p => p.Data.Any(v => !float.IsFinite(v)) || (p.Grad is not null && p.Grad.Data.Any(v => !float.IsFinite(v))));
}
