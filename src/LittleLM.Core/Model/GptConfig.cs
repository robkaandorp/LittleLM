namespace LittleLM.Core;

/// <summary>
/// The architecture of a model: the handful of numbers that decide its size and shape. Nothing here
/// depends on data or training; it is the "blueprint" a <see cref="Gpt"/> is built from.
/// </summary>
/// <param name="VocabSize">Number of distinct tokens (65 for Tiny Shakespeare, character-level).</param>
/// <param name="ContextLength">Maximum number of tokens the model looks back at.</param>
/// <param name="DModel">Width of the residual stream — the embedding dimension of every position.</param>
/// <param name="NLayers">Number of Transformer blocks.</param>
/// <param name="NHeads">Attention heads per block; <see cref="DModel"/> must be divisible by it.</param>
/// <param name="DFeedForward">Hidden width of the MLP in each block; <c>4 × DModel</c> by default.</param>
/// <param name="InitStd">Standard deviation of the Gaussian initialisation of every weight (GPT-2 uses 0.02).</param>
/// <param name="GeluKind">
/// Which GELU the MLPs use. The default is GPT-2's tanh approximation (what LittleLM trains); nanoGPT
/// uses <c>torch.nn.GELU()</c>'s exact erf form, so imported checkpoints carry that choice.
/// </param>
/// <param name="Bias">
/// True gives linear layers and layer norms their usual trainable biases. False matches nanoGPT's
/// <c>bias=False</c> configuration: those tensors still exist as fixed zeros but are not parameters.
/// </param>
public sealed record GptConfig(int VocabSize, int ContextLength, int DModel = 128, int NLayers = 4, int NHeads = 4, int? DFeedForward = null, float InitStd = 0.02f, GeluKind Gelu = GeluKind.TanhApproximate, bool Bias = true)
{
    /// <summary>The configuration the design document trains first: ≈ 0.8 M parameters on Tiny Shakespeare.</summary>
    public static GptConfig Reference(int vocabSize = 65) => new(VocabSize: vocabSize, ContextLength: 128, DModel: 128, NLayers: 4, NHeads: 4);

    /// <summary>
    /// A configuration about a tenth the size (≈ 80 k parameters) that learns the same lessons in a fraction of the
    /// time — the default of the M7 trainer while the kernels are plain loops (M9 makes the reference one fast).
    /// </summary>
    public static GptConfig Small(int vocabSize = 65) => new(VocabSize: vocabSize, ContextLength: 64, DModel: 64, NLayers: 2, NHeads: 4, DFeedForward: 128);

    /// <summary>Hidden width of the MLP: <c>4 × DModel</c> unless given.</summary>
    public int FeedForward => DFeedForward ?? 4 * DModel;

    /// <summary>Width of one attention head.</summary>
    public int HeadDim => DModel / NHeads;

    /// <summary>Throws if the numbers cannot describe a model.</summary>
    public void Validate()
    {
        if (VocabSize <= 0 || ContextLength <= 1 || DModel <= 0 || NLayers <= 0 || NHeads <= 0 || FeedForward <= 0 || InitStd <= 0f || !float.IsFinite(InitStd))
        {
            throw new ArgumentException($"Invalid GPT configuration: {this}");
        }

        if (DModel % NHeads != 0)
        {
            throw new ArgumentException($"d_model {DModel} must be divisible by the number of heads {NHeads}.");
        }

        if (!Enum.IsDefined(Gelu))
        {
            throw new ArgumentException($"Unknown GELU kind {Gelu}.", nameof(Gelu));
        }
    }

    /// <summary>
    /// The number of trainable scalars a model of this shape has — the arithmetic of design §3.3, written
    /// as a formula so it can be checked against the model that is actually built.
    /// </summary>
    /// <remarks>
    /// Per block with biases: attention has four projections <c>d → d</c> with biases, <c>4·(d² + d)</c>;
    /// the MLP has <c>d → f</c> and <c>f → d</c> with biases, <c>d·f + f + f·d + d</c>; two layer norms have
    /// a scale and a shift each, <c>4·d</c>. Around the blocks: token embeddings <c>V·d</c>, position
    /// embeddings <c>T·d</c>, a final layer norm <c>2·d</c>, and the logits head <c>d·V + V</c>.
    /// With <see cref="Bias"/> false every bias/shift term disappears from the count (the zeros are not
    /// parameters); token and position embeddings, the two gamma vectors per block and the head remain.
    /// </remarks>
    public long ExpectedParameterCount()
    {
        var d = DModel;
        var f = FeedForward;
        var perBlock = 4L * (d * d + (Bias ? d : 0)) + (long)d * f + (Bias ? f : 0) + (long)f * d + (Bias ? d : 0) + (Bias ? 4L * d : 2L * d);
        return NLayers * perBlock + (long)VocabSize * d + (long)ContextLength * d + (Bias ? 2L * d : d) + (long)d * VocabSize + (Bias ? VocabSize : 0);
    }

    public override string ToString() => $"vocab {VocabSize}, context {ContextLength}, d_model {DModel}, {NLayers} layers, {NHeads} heads, d_ff {FeedForward}{(Gelu == GeluKind.ExactErf ? ", gelu exact" : "")}{(Bias ? "" : ", no bias")}";
}
