namespace LittleLM.Core;

/// <summary>
/// Layer normalisation as a layer: every position's vector is standardised to zero mean and unit
/// variance, then scaled by <see cref="Gamma"/> and shifted by <see cref="Beta"/>.
/// </summary>
/// <remarks>
/// <para>
/// The computation is <see cref="Functions.LayerNorm"/>, verified by gradient checks in M2; this class adds
/// the two learned vectors and the <see cref="ILayer"/> convention. Initially <c>gamma = 1</c> and
/// <c>beta = 0</c>, so the layer starts as a pure standardisation and learns what to emphasise.
/// </para>
/// <para>
/// In a Transformer block it is applied *before* each sub-layer ("pre-norm"), on the input of the sub-layer
/// only — the residual stream itself is never normalised, so the identity path from the embeddings to the
/// logits stays intact through any depth. This is why very deep stacks remain trainable (§2.4).
/// </para>
/// </remarks>
public sealed class LayerNorm : ILayer
{
    /// <summary>Per-feature scale, initially all ones.</summary>
    public Tensor Gamma { get; }

    /// <summary>Per-feature shift, initially all zeros.</summary>
    public Tensor Beta { get; }

    /// <summary>Width of the vectors that are normalised.</summary>
    public int Dim { get; }

    /// <summary>Small constant inside the square root that guards against a zero variance.</summary>
    public float Eps { get; }

    /// <summary>Whether beta is trainable (false for bias-free nanoGPT imports).</summary>
    public bool HasBias { get; }

    /// <param name="dim">Width of the vectors to normalise.</param>
    /// <param name="eps">Variance floor; 1e-5 as in the reference implementations.</param>
    /// <param name="bias">
    /// False makes <see cref="Beta"/> a fixed zero vector rather than a parameter, matching nanoGPT's
    /// <c>bias=False</c> layer norm. Gamma remains trainable either way.
    /// </param>
    public LayerNorm(int dim, float eps = 1e-5f, bool bias = true)
    {
        if (dim <= 0)
        {
            throw new ArgumentException($"LayerNorm needs a positive width, got {dim}.", nameof(dim));
        }

        Dim = dim;
        Eps = eps;
        HasBias = bias;
        Gamma = Tensor.Ones(dim).RequireGrad();
        Beta = bias ? Tensor.Zeros(dim).RequireGrad() : Tensor.Zeros(dim);
    }

    /// <summary>Normalises every last-axis slice of <paramref name="x"/> (one vector per position).</summary>
    public Tensor Forward(Tensor x)
    {
        if (x.Cols != Dim)
        {
            throw new ShapeException($"LayerNorm expects inputs with {Dim} features, got {x.Describe()}.");
        }

        return Functions.LayerNorm(x, Gamma, Beta, Eps);
    }

    public IReadOnlyList<Tensor> Parameters() => HasBias ? [Gamma, Beta] : [Gamma];
}
