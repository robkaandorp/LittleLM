namespace LittleLM.Core;

/// <summary>
/// A multi-layer perceptron: <c>Linear → activation → Linear</c> (§2.3). The hidden layer is what
/// lets the network represent functions a single linear layer cannot — but only if the activation
/// in between is non-linear.
/// </summary>
public sealed class Mlp : ILayer
{
    public Linear Hidden { get; }

    public Linear Output { get; }

    /// <summary>The non-linearity between the two linear layers, e.g. <see cref="Functions.Relu"/> or <see cref="Functions.Tanh"/>.</summary>
    public Func<Tensor, Tensor> Activation { get; }

    /// <param name="hiddenInit">
    /// Initialisation of the hidden layer: Kaiming by default (suits ReLU); pass <see cref="Init.Xavier"/>
    /// for tanh or sigmoid.
    /// </param>
    /// <param name="outputInit">
    /// Initialisation of the output layer: Xavier by default. A Transformer block passes a smaller scale
    /// here, because this layer writes into a residual stream (see <see cref="TransformerBlock"/>).
    /// </param>
    public Mlp(
        int inFeatures,
        int hiddenFeatures,
        int outFeatures,
        Random random,
        Func<Tensor, Tensor>? activation = null,
        Func<int, int, Random, Tensor>? hiddenInit = null,
        Func<int, int, Random, Tensor>? outputInit = null,
        bool bias = true)
    {
        Activation = activation ?? Functions.Relu;
        Hidden = new Linear(inFeatures, hiddenFeatures, random, hiddenInit ?? Init.Kaiming, bias);
        Output = new Linear(hiddenFeatures, outFeatures, random, outputInit ?? Init.Xavier, bias);
    }

    public Tensor Forward(Tensor x) => Output.Forward(Activation(Hidden.Forward(x)));

    public IReadOnlyList<Tensor> Parameters() => [.. Hidden.Parameters(), .. Output.Parameters()];
}
