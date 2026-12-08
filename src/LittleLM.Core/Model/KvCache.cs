namespace LittleLM.Core;

/// <summary>
/// The keys and values one attention layer has already computed for the current generation window.
/// The layout is <c>[head, position, head_dim]</c>, so one position of one head is a contiguous
/// vector — exactly what the incremental attention kernel reads.
/// </summary>
internal sealed class LayerKvCache
{
    internal LayerKvCache(int heads, int context, int headDim)
    {
        Heads = heads;
        Context = context;
        HeadDim = headDim;
        Keys = new float[heads * context * headDim];
        Values = new float[heads * context * headDim];
    }

    internal int Heads { get; }

    internal int Context { get; }

    internal int HeadDim { get; }

    internal float[] Keys { get; }

    internal float[] Values { get; }
}

/// <summary>
/// The key/value state of an autoregressive generation: one <see cref="LayerKvCache"/> per Transformer
/// block, plus the number of positions currently stored. A prompt is processed once ("prefill"); after
/// that each new token only computes its own query, key and value.
/// </summary>
/// <remarks>
/// <para>
/// This is inference state, not model state: it has no gradients and is deliberately separate from
/// <see cref="Gpt"/>. Call <see cref="Gpt.NewCache"/> to allocate a cache with the right shapes, pass it to
/// <see cref="Gpt.ForwardCached"/>, and reuse it for the next token.
/// </para>
/// <para>
/// <b>Absolute positions.</b> LittleLM learns one position vector per slot (0 … context − 1). Once a
/// window is full and slides one token to the right, every remaining token changes position, so its
/// cached keys and values are no longer valid. <see cref="Gpt.ForwardCached"/> therefore refuses to
/// overflow the cache. <see cref="Generator"/> handles that case by falling back to the ordinary
/// whole-window forward pass, which is exactly what generation did before M10.
/// </para>
/// </remarks>
public sealed class GptCache
{
    private readonly Gpt _owner;
    private readonly LayerKvCache[] _layers;

    internal GptCache(Gpt owner)
    {
        _owner = owner;
        Config = owner.Config;
        _layers = new LayerKvCache[Config.NLayers];
        for (var i = 0; i < _layers.Length; i++)
        {
            _layers[i] = new LayerKvCache(Config.NHeads, Config.ContextLength, Config.HeadDim);
        }
    }

    /// <summary>The architecture this cache was allocated for.</summary>
    public GptConfig Config { get; }

    /// <summary>Number of token positions currently stored (0 after <see cref="Reset"/>).</summary>
    public int Length { get; private set; }

    /// <summary>Maximum number of positions: the model's context length.</summary>
    public int Capacity => Config.ContextLength;

    /// <summary>How many more positions can be appended before the window is full.</summary>
    public int Remaining => Capacity - Length;

    /// <summary>True when a full context is cached; the next append would need to slide the window.</summary>
    public bool IsFull => Length == Capacity;

    /// <summary>Forgets all stored positions so the cache can be reused for a new prompt.</summary>
    public void Reset() => Length = 0;

    internal LayerKvCache Layer(int index) => _layers[index];

    internal void EnsureCompatible(Gpt model)
    {
        ArgumentNullException.ThrowIfNull(model);
        if (!ReferenceEquals(_owner, model))
        {
            throw new ArgumentException(
                "This cache belongs to a different Gpt instance. Create it with model.NewCache() on the model that will use it.");
        }
    }

    internal void Advance(int tokens)
    {
        if (tokens < 0 || tokens > Remaining)
        {
            throw new InvalidOperationException($"Cannot append {tokens} tokens to a cache with {Remaining} free slots.");
        }

        Length += tokens;
    }
}
