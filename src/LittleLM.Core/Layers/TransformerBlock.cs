namespace LittleLM.Core;

/// <summary>
/// One Transformer block: a residual stream that passes through unchanged, plus two sub-layers that
/// *add* to it — attention, then an MLP — each applied to a normalised copy of the stream ("pre-norm"):
/// <c>y = x + Attention(LayerNorm₁(x))</c>, <c>z = y + MLP(LayerNorm₂(y))</c>.
/// </summary>
/// <remarks>
/// <para>
/// <b>Why the shortcut.</b> A block does not transform its input, it *adds a correction* to it. With the
/// residual projections initialised small, a fresh block is close to the identity, so a stack of any depth
/// starts out as a well-behaved function and the gradient of the loss reaches the embeddings through the
/// identity path without being squashed by every block on the way. Stacking plain layers (`z = MLP(Attn(x))`)
/// loses that: each layer must learn to "pass through" as well as to do its job.
/// </para>
/// <para>
/// <b>Why normalise the sub-layer's input and not the stream.</b> The attention scores and the MLP are
/// sensitive to the scale of their input; normalising keeps them in a healthy range whatever the
/// embeddings and the previous blocks produce. Normalising the stream itself would erase information the
/// shortcut was meant to preserve.
/// </para>
/// <para>
/// <b>Initialisation.</b> Weights are Gaussian with <c>InitStd</c> (0.02, GPT-2's choice); the two
/// projections that write into the stream (the attention output projection and the MLP output) are scaled
/// down by <c>1/√(2·n_layers)</c>, so that a deeper stack does not grow the stream's variance layer by layer.
/// </para>
/// </remarks>
public sealed class TransformerBlock : ILayer
{
    /// <summary>Normalises the attention sub-layer's input.</summary>
    public LayerNorm Norm1 { get; }

    /// <summary>Self-attention: every position gathers from the other positions.</summary>
    public MultiHeadAttention Attention { get; }

    /// <summary>Normalises the MLP sub-layer's input.</summary>
    public LayerNorm Norm2 { get; }

    /// <summary>The per-position feed-forward network, <c>d_model → d_ff → d_model</c> with GELU.</summary>
    public Mlp FeedForward { get; }

    public TransformerBlock(GptConfig config, Random random)
    {
        config.Validate();
        var d = config.DModel;
        var residualScale = 1f / MathF.Sqrt(2f * config.NLayers);
        var scale = config.InitStd;

        Norm1 = new LayerNorm(d, bias: config.Bias);
        Attention = new MultiHeadAttention(
            d,
            config.NHeads,
            random,
            projectionInit: (fanIn, fanOut, r) => Init.Normal([fanIn, fanOut], r, scale),
            outputInit: (fanIn, fanOut, r) => Init.Normal([fanIn, fanOut], r, scale * residualScale),
            bias: config.Bias);
        Norm2 = new LayerNorm(d, bias: config.Bias);
        FeedForward = new Mlp(
            d,
            config.FeedForward,
            d,
            random,
            activation: config.Gelu == GeluKind.ExactErf ? Functions.GeluExact : Functions.Gelu,
            hiddenInit: (fanIn, fanOut, r) => Init.Normal([fanIn, fanOut], r, scale),
            outputInit: (fanIn, fanOut, r) => Init.Normal([fanIn, fanOut], r, scale * residualScale),
            bias: config.Bias);
    }

    /// <summary>Applies the block to <paramref name="x"/> of shape <c>[batch, context, d_model]</c>; same shape out.</summary>
    public Tensor Forward(Tensor x)
    {
        var y = x + Attention.Forward(Norm1.Forward(x));
        return y + FeedForward.Forward(Norm2.Forward(y));
    }

    /// <summary>
    /// Prefill half of a cached generation: stores this block's keys/values for the prompt and returns
    /// the same activations as <see cref="Forward"/>. Kept beside <see cref="Forward"/> so the two
    /// paths can be compared line by line.
    /// </summary>
    internal Tensor ForwardCachedPrefill(Tensor x, LayerKvCache cache)
    {
        var y = x + Attention.Prefill(Norm1.Forward(x), cache);
        return y + FeedForward.Forward(Norm2.Forward(y));
    }

    /// <summary>
    /// Decode half of a cached generation: one new position through this block, attending to the
    /// keys/values already stored by <see cref="ForwardCachedPrefill"/>.
    /// </summary>
    internal Tensor ForwardCachedDecode(Tensor x, LayerKvCache cache, int position)
    {
        var y = x + Attention.Decode(Norm1.Forward(x), cache, position);
        return y + FeedForward.Forward(Norm2.Forward(y));
    }

    public IReadOnlyList<Tensor> Parameters() =>
        [.. Norm1.Parameters(), .. Attention.Parameters(), .. Norm2.Parameters(), .. FeedForward.Parameters()];
}
