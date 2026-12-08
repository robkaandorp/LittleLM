namespace LittleLM.Core;

/// <summary>
/// A dense (fully connected) layer — the "neuron" of §2.2 written as a matrix:
/// <c>y = x·W + b</c>, with W of shape <c>[in, out]</c> and b of length <c>out</c>.
/// </summary>
/// <remarks>
/// <para>
/// Each column of W is one neuron's weight vector; the bias vector b is added to every row of the
/// result (<see cref="TensorMath.AddToRows"/>). A batch of inputs simply has more rows: x may be
/// <c>[n, in]</c> or <c>[batch, n, in]</c>; the weight matrix is shared by all of them.
/// </para>
/// <para>
/// Initialisation matters: too large and the activations explode through the stack, too small and
/// the gradients vanish. <see cref="Init.Xavier"/> is the default here; choose <see cref="Init.Kaiming"/>
/// for ReLU-style activations.
/// </para>
/// </remarks>
public sealed class Linear : ILayer
{
    /// <summary>Weight matrix, shape <c>[In, Out]</c>.</summary>
    public Tensor Weight { get; }

    /// <summary>Bias vector, length <c>Out</c>.</summary>
    public Tensor Bias { get; }

    public int In { get; }

    public int Out { get; }

    public Linear(int inFeatures, int outFeatures, Random random, Func<int, int, Random, Tensor>? init = null, bool bias = true)
    {
        In = inFeatures;
        Out = outFeatures;
        HasBias = bias;
        Weight = (init ?? Init.Xavier)(inFeatures, outFeatures, random).RequireGrad();
        Bias = bias ? Tensor.Zeros(outFeatures).RequireGrad() : Tensor.Zeros(outFeatures);
    }

    /// <summary>Whether this layer has a trainable bias. False for bias-free nanoGPT imports.</summary>
    public bool HasBias { get; }

    public Tensor Forward(Tensor x)
    {
        if (x.Cols != In)
        {
            throw new ShapeException($"Linear expects inputs with {In} features, got {x.Describe()}.");
        }

        return TensorMath.AddToRows(TensorMath.MatMul(x, Weight), Bias);
    }

    public IReadOnlyList<Tensor> Parameters() => HasBias ? [Weight, Bias] : [Weight];
}
