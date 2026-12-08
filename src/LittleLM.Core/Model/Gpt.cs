namespace LittleLM.Core;

/// <summary>
/// The whole model: token and position embeddings → n Transformer blocks → a final layer norm → a linear
/// head that scores every token of the vocabulary at every position. The decoder-only GPT architecture of
/// design §3.1.
/// </summary>
/// <remarks>
/// <para>
/// <b>Shapes.</b> Token IDs of shape <c>[batch, context]</c> go in; logits of shape <c>[batch, context, vocab]</c>
/// come out. The vector at position t has only ever seen tokens 0 … t (the causal mask), so
/// <c>logits[b, t]</c> is a prediction of the token at position t + 1 — that is what <see cref="NextTokenLoss"/>
/// measures.
/// </para>
/// <para>
/// <b>Parameters.</b> The logits head is a separate matrix, not tied to the token embedding table. Tying the
/// two (the same numbers serve as input and output vocabulary) saves <c>d_model·vocab</c> parameters and
/// is common in GPT-2; we keep them apart to keep the parameter arithmetic of §3.3 obvious.
/// </para>
/// </remarks>
public sealed class Gpt : IParameterized
{
    public GptConfig Config { get; }

    /// <summary>Token embedding table, shape <c>[vocab, d_model]</c>.</summary>
    public Embedding Tokens { get; }

    /// <summary>Position embedding table, shape <c>[context, d_model]</c>.</summary>
    public PositionalEmbedding Positions { get; }

    /// <summary>The blocks, in the order data flows through them.</summary>
    public IReadOnlyList<TransformerBlock> Blocks { get; }

    /// <summary>A last normalisation before the head, so the head sees a well-scaled input.</summary>
    public LayerNorm FinalNorm { get; }

    /// <summary>Linear head, <c>d_model → vocab</c>: the logits for the next token.</summary>
    public Linear Head { get; }

    public Gpt(GptConfig config, Random random)
    {
        config.Validate();
        Config = config;
        Tokens = new Embedding(config.VocabSize, config.DModel, random, config.InitStd);
        Positions = new PositionalEmbedding(config.ContextLength, config.DModel, random, config.InitStd);
        Blocks = Enumerable.Range(0, config.NLayers).Select(_ => new TransformerBlock(config, random)).ToList();
        FinalNorm = new LayerNorm(config.DModel, bias: config.Bias);
        Head = new Linear(config.DModel, config.VocabSize, random, (fanIn, fanOut, r) => Init.Normal([fanIn, fanOut], r, config.InitStd), config.Bias);
    }

    /// <summary>
    /// Allocates the key/value state for one generation. The cache holds no gradients and can be
    /// reused after <see cref="GptCache.Reset"/>; its shapes come from this model's configuration.
    /// </summary>
    public GptCache NewCache() => new(this);

    /// <summary>
    /// Runs the model on <paramref name="ids"/>: one row of <paramref name="batch"/> × context token IDs
    /// (row-major, <c>ids[b·context + t]</c>). Returns the logits, shape <c>[batch, context, vocab]</c>.
    /// </summary>
    public Tensor Forward(ReadOnlySpan<int> ids, int batch)
    {
        if (batch <= 0 || ids.Length % batch != 0)
        {
            throw new ShapeException($"Expected {ids.Length} token ids to form {batch} equal rows.");
        }

        var context = ids.Length / batch;
        if (context > Config.ContextLength)
        {
            throw new ShapeException($"A context of {context} tokens exceeds the model's maximum of {Config.ContextLength}.");
        }

        var x = Tokens.Forward(ids, batch, context) + Positions.Forward(context, batch);   // [B, T, d]
        foreach (var block in Blocks)
        {
            x = block.Forward(x);
        }

        return Head.Forward(FinalNorm.Forward(x));
    }

    /// <summary>
    /// Incremental forward pass for generation. On an empty cache this is <em>prefill</em>: all
    /// <paramref name="ids"/> are evaluated in one ordinary causal pass and their per-layer keys and
    /// values are retained. On a non-empty cache it is <em>decode</em>: <paramref name="ids"/> must
    /// contain exactly the one new token, and only that position goes through the layers.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The result is the logits of the positions just processed: shape <c>[1, n, vocab]</c>, where
    /// <c>n</c> is the prompt length during prefill and 1 during decode. It matches the corresponding
    /// slice of <see cref="Forward"/> on the same window within float tolerance; that equivalence is
    /// the acceptance test for the cache.
    /// </para>
    /// <para>
    /// <paramref name="cache"/> must come from this model (<see cref="NewCache"/>). Generation runs
    /// under <see cref="GradMode.NoGrad"/>; the cache stores no graph and is not a training feature.
    /// </para>
    /// </remarks>
    public Tensor ForwardCached(ReadOnlySpan<int> ids, GptCache cache)
    {
        ArgumentNullException.ThrowIfNull(cache);
        cache.EnsureCompatible(this);
        if (GradMode.IsEnabled)
        {
            throw new InvalidOperationException("Cached decoding is inference-only; run it inside GradMode.NoGrad().");
        }

        if (ids.Length == 0)
        {
            throw new ArgumentException("Cached forward needs at least one token.", nameof(ids));
        }

        if (cache.Length == 0)
        {
            if (ids.Length > Config.ContextLength)
            {
                throw new ShapeException($"A prompt of {ids.Length} tokens exceeds the model's context of {Config.ContextLength}.");
            }

            var x = Tokens.Forward(ids, 1, ids.Length) + Positions.Forward(ids.Length, 1);
            for (var i = 0; i < Blocks.Count; i++)
            {
                x = Blocks[i].ForwardCachedPrefill(x, cache.Layer(i));
            }

            cache.Advance(ids.Length);
            return Head.Forward(FinalNorm.Forward(x));
        }

        if (cache.IsFull)
        {
            throw new InvalidOperationException(
                $"The cache is full at {cache.Capacity} tokens. Slide the window with Gpt.Forward instead of appending.");
        }

        if (ids.Length != 1)
        {
            throw new ArgumentException($"After prefill, cached decoding takes one new token at a time; got {ids.Length}.", nameof(ids));
        }

        var position = cache.Length;
        var token = Tokens.Forward(ids, 1, 1) + Positions.ForwardRange(position, 1, 1);
        for (var i = 0; i < Blocks.Count; i++)
        {
            token = Blocks[i].ForwardCachedDecode(token, cache.Layer(i), position);
        }

        cache.Advance(1);
        return Head.Forward(FinalNorm.Forward(token));
    }

    /// <summary>
    /// The training objective on a <see cref="Batch"/>: the mean cross-entropy of predicting <c>Targets[b, t]</c>
    /// from <c>Inputs[b, 0 … t]</c>, over every position of the batch. An untrained model scores about
    /// <c>ln(vocab)</c>; a perfect one 0. Returns a tensor of shape <c>[1]</c> to call <c>Backward()</c> on.
    /// </summary>
    public Tensor LossOn(Batch batch) =>
        Functions.CrossEntropyLoss(
            Forward(batch.Inputs, batch.BatchSize).Reshape(batch.BatchSize * batch.Context, Config.VocabSize),
            batch.Targets);

    /// <summary>
    /// The same objective for a bare window of token IDs per row (<c>context</c> tokens, no targets given): here the
    /// target of position <c>t</c> is the token at <c>t + 1</c> *within the window*, so the last position of each
    /// row has no target and is not scored. <see cref="LossOn"/> is what training uses; this is the convenience
    /// for a tensor of IDs alone.
    /// </summary>
    public Tensor NextTokenLoss(ReadOnlySpan<int> ids, int batch)
    {
        var logits = Forward(ids, batch);
        var context = logits.Shape[1];
        if (context < 2)
        {
            throw new ShapeException("NextTokenLoss needs at least two tokens per row: one to predict from, one to predict.");
        }

        var vocab = Config.VocabSize;
        var kept = batch * (context - 1);
        var targets = new int[kept];
        var selection = new Tensor(kept, batch * context);
        for (var b = 0; b < batch; b++)
        {
            for (var t = 0; t < context - 1; t++)
            {
                var row = b * (context - 1) + t;
                targets[row] = ids[b * context + t + 1];
                selection[row, b * context + t] = 1f;
            }
        }

        // The selection matrix is a one-hot "keep these rows" operation: row r of the product is logits row r.
        return Functions.CrossEntropyLoss(TensorMath.MatMul(selection, logits.Reshape(batch * context, vocab)), targets);
    }

    public IReadOnlyList<Tensor> Parameters()
    {
        var parameters = new List<Tensor>();
        parameters.AddRange(Tokens.Parameters());
        parameters.AddRange(Positions.Parameters());
        foreach (var block in Blocks)
        {
            parameters.AddRange(block.Parameters());
        }

        parameters.AddRange(FinalNorm.Parameters());
        parameters.AddRange(Head.Parameters());
        return parameters;
    }

    /// <summary>
    /// The architecture and the parameter count of every component, as a table. The total is compared
    /// with the formula of design §3.3, so that the hand arithmetic, the formula and the built model agree.
    /// </summary>
    public string Describe()
    {
        var d = Config.DModel;
        var sb = new System.Text.StringBuilder();
        sb.AppendLine($"GPT — {Config}");
        static void Row(System.Text.StringBuilder sb, string label, long count) => sb.Append(' ').Append(label.PadRight(56)).Append(count.ToString("N0").PadLeft(10)).AppendLine();
        Row(sb, "token embeddings   [vocab, d_model]", Tokens.ParameterCount());
        Row(sb, "position embeddings [context, d_model]", Positions.ParameterCount());
        var attention = Blocks[0].Attention.ParameterCount();
        var mlp = Blocks[0].FeedForward.ParameterCount();
        var norms = Blocks[0].Norm1.ParameterCount() + Blocks[0].Norm2.ParameterCount();
        for (var i = 0; i < Blocks.Count; i++)
        {
            sb.AppendLine($"  block {i + 1} of {Blocks.Count}");
            Row(sb, $"    attention   4 × [{d}, {d}]{(Config.Bias ? " + biases" : "")}", attention);
            Row(sb, $"    mlp         [{d}, {Config.FeedForward}] + [{Config.FeedForward}, {d}]{(Config.Bias ? " + biases" : "")}", mlp);
            Row(sb, $"    layer norms 2 × ({(Config.Bias ? $"{d} + {d}" : d.ToString())})", norms);
            Row(sb, "    block total", Blocks[i].ParameterCount());
        }

        Row(sb, "final layer norm", FinalNorm.ParameterCount());
        Row(sb, $"logits head  [{d}, {Config.VocabSize}]{(Config.Bias ? " + bias" : "")}", Head.ParameterCount());
        Row(sb, "total", this.ParameterCount());
        sb.AppendLine($"  {Config.ExpectedParameterCount():N0} expected; the model and the formula {(this.ParameterCount() == Config.ExpectedParameterCount() ? "agree" : "DISAGREE")}.");
        return sb.ToString();
    }
}
