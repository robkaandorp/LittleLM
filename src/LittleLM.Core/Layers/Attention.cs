namespace LittleLM.Core;

/// <summary>
/// Direct head split/merge kernels. They perform exactly the [B,T,H,d] ↔ [B,H,T,d] permutation
/// that attention needs, but with contiguous block copies instead of a general transpose.
/// </summary>
internal static class HeadLayout
{
    /// <summary>[B, T, H, d] → [B, H, T, d], one T×d block copied per (B, H).</summary>
    internal static Tensor SplitHeads(Tensor x)
    {
        var b = x.Shape[0];
        var t = x.Shape[1];
        var h = x.Shape[2];
        var d = x.Shape[3];
        var result = new Tensor(b, h, t, d);
        for (var batch = 0; batch < b; batch++)
        {
            for (var head = 0; head < h; head++)
            {
                for (var position = 0; position < t; position++)
                {
                    var source = ((batch * t + position) * h + head) * d;
                    var destination = ((batch * h + head) * t + position) * d;
                    VectorMath.Copy(x.Data, source, result.Data, destination, d);
                }
            }
        }

        return Tensor.Track(result, [x], static (self, xx) =>
            xx.AddGrad(MergeHeads(self.Grad!).Reshape(xx.Shape.ToArray())));
    }

    /// <summary>
    /// [B, H, T, d] → [B, T, H·d], the inverse permutation with the head and feature axes
    /// flattened — exactly the tensor the output projection consumes.
    /// </summary>
    internal static Tensor MergeHeads(Tensor x)
    {
        var b = x.Shape[0];
        var h = x.Shape[1];
        var t = x.Shape[2];
        var d = x.Shape[3];
        var result = new Tensor(b, t, h * d);
        for (var batch = 0; batch < b; batch++)
        {
            for (var position = 0; position < t; position++)
            {
                for (var head = 0; head < h; head++)
                {
                    var source = ((batch * h + head) * t + position) * d;
                    var destination = (batch * t + position) * h * d + head * d;
                    VectorMath.Copy(x.Data, source, result.Data, destination, d);
                }
            }
        }

        var splitShape = new[] { b, t, h, d };
        return Tensor.Track(result, [x], (self, xx) =>
            xx.AddGrad(SplitHeads(self.Grad!.Reshape(splitShape))));
    }
}

/// <summary>
/// What an attention computation produced: the output vectors, and the attention weights that
/// produced them (shape <c>[…, queries, keys]</c>, every row summing to 1). The weights are the
/// same tensor that was multiplied by the values — returning them costs nothing extra, and they
/// are what an attention heatmap shows.
/// </summary>
public readonly record struct AttentionOutput(Tensor Output, Tensor AttentionWeights);

/// <summary>
/// Scaled dot-product attention, the core of a Transformer — written as the formula from the paper:
/// <c>softmax(q·kᵀ / √d) · v</c>.
/// </summary>
/// <remarks>
/// <para>
/// <b>The intuition.</b> Each query vector <c>q_i</c> asks a question; each key vector <c>k_j</c> advertises
/// what position j has to offer. The dot product <c>q_i·k_j</c> scores how well position j answers
/// position i's question. The softmax turns the row of scores into weights that sum to 1, and the output
/// is the weighted average of the value vectors <c>v_j</c> — what position j actually passes on.
/// </para>
/// <para>
/// <b>The scale 1/√d.</b> If the components of q and k are independent with mean 0 and variance 1, the
/// dot product of two d-dimensional vectors has variance d, so its typical size grows as √d. Dividing by
/// √d brings the scores back to a typical size of 1 whatever d is. Without it, large d would push the
/// scores far apart, the softmax would saturate towards a one-hot vector, and its gradient (which
/// contains the factor <c>p(1−p)</c>) would vanish: the model could not learn *where* to look.
/// </para>
/// <para>
/// <b>The causal mask</b> sets the scores of every position after the query to −∞ before the softmax,
/// so position i can only read positions 0 … i. A language model must predict the next token from the
/// past alone; without the mask it could simply copy the answer from the next position.
/// </para>
/// <para>
/// <b>Shapes.</b> q, k and v share their leading (batch, and later head) dimensions; the last two are
/// <c>[T, d_head]</c> for all three, so the same sequence length is required for keys, values and queries.
/// </para>
/// <para>
/// Every step is an operation the autograd engine already knows — matmul, transpose, scalar multiply,
/// mask, softmax — so attention has no hand-written backward pass at all: its gradient is the chain rule
/// applied to these pieces, and the numerical gradient checks in the tests verify that.
/// </para>
/// </remarks>
public static class ScaledDotProductAttention
{
    /// <summary>
    /// Computes <c>softmax((q·kᵀ / √d) + causal_mask) · v</c> for q, k, v of shape <c>[…, T, d]</c>.
    /// Set <paramref name="causal"/> to false to let every position see the whole sequence (an encoder,
    /// or a visualisation of what the mask prevents).
    /// </summary>
    public static AttentionOutput Compute(Tensor q, Tensor k, Tensor v, bool causal = true)
    {
        if (q.Rank < 2 || q.Rank != k.Rank || q.Rank != v.Rank)
        {
            throw new ShapeException(
                $"Attention needs q, k and v of the same rank ≥ 2, got {Format.Shape(q.Shape)}, {Format.Shape(k.Shape)} and {Format.Shape(v.Shape)}.");
        }

        RequireLeadingMatch(q, k);
        RequireLeadingMatch(q, v);
        if (q.Rows != k.Rows || q.Rows != v.Rows)
        {
            throw new ShapeException($"Attention needs as many keys and values as queries, got {q.Rows} queries, {k.Rows} keys, {v.Rows} values.");
        }

        if (q.Cols != k.Cols)
        {
            throw new ShapeException($"Attention needs q and k of the same width, got {q.Cols} and {k.Cols}.");
        }

        return ComputeChecked(q, k, v, causal);
    }

    /// <summary>
    /// Runs attention on tensors whose shapes have been validated by a caller (the multi-head layer),
    /// which avoids re-checking three reshapes it created itself.
    /// </summary>
    internal static AttentionOutput ComputeChecked(Tensor q, Tensor k, Tensor v, bool causal)
    {
        var scale = 1f / MathF.Sqrt(q.Cols);                 // 1/√d_head
        var scores = TensorMath.MatMul(q, TensorMath.Transpose(k, k.Rank - 2, k.Rank - 1)) * scale;   // [.., T, T]
        if (causal)
        {
            scores = TensorMath.ApplyCausalMask(scores);
        }

        var weights = TensorMath.Softmax(scores);            // over the last axis: the keys
        var output = TensorMath.MatMul(weights, v);         // [.., T, d]
        return new AttentionOutput(output, weights);
    }

    private static void RequireLeadingMatch(Tensor q, Tensor other)
    {
        for (var d = 0; d < q.Rank - 2; d++)
        {
            if (q.Shape[d] != other.Shape[d])
            {
                throw new ShapeException($"Attention batch dimensions differ: {Format.Shape(q.Shape)} vs {Format.Shape(other.Shape)}.");
            }
        }
    }
}

/// <summary>
/// Multi-head self-attention: <c>heads</c> independent attention "heads" over the same input, whose
/// outputs are concatenated and projected back to the model width.
/// </summary>
/// <remarks>
/// <para>
/// <b>Self</b>-attention: q, k and v are all computed from the same sequence x by three learned
/// linear projections (<c>q = x·W_q</c>, <c>k = x·W_k</c>, <c>v = x·W_v</c>), so every position can look
/// at every other position of the same sequence.
/// </para>
/// <para>
/// <b>Heads.</b> Instead of one attention over the whole width <c>d_model</c>, the projections are
/// split into <c>H</c> slices of <c>d_head = d_model / H</c> each, and each slice runs its own attention
/// with its own scores. One head can learn to look at the previous token while another looks for
/// repeated words — the same dot-product operation, with different learned questions. Each head sees
/// only <c>d_head</c> numbers per position, so the total computation is the same as one full-width head,
/// and the concatenated outputs are mixed by the output projection <c>W_o</c>.
/// </para>
/// <para>
/// <b>Shapes.</b> <c>x [B, T, d_model] → q [B, T, d_model] → reshape [B, T, H, d_head] → transpose
/// [B, H, T, d_head] → attention → [B, H, T, d_head] → transpose [B, T, H, d_head] → reshape
/// [B, T, d_model] → ·W_o + b_o</c>. A batch dimension is required: every tensor in the model is
/// <c>[batch, …]</c>, and keeping it mandatory is one less special case.
/// </para>
/// <para>
/// <b>Parameters.</b> Four <see cref="Linear"/> layers of <c>d_model → d_model</c> with bias:
/// <c>4·(d_model² + d_model)</c> per attention layer.
/// </para>
/// </remarks>
public sealed class MultiHeadAttention : ILayer
{
    /// <summary>Query projection <c>W_q</c>: what position i is looking for.</summary>
    public Linear QueryProjection { get; }

    /// <summary>Key projection <c>W_k</c>: what position j advertises.</summary>
    public Linear KeyProjection { get; }

    /// <summary>Value projection <c>W_v</c>: what position j passes on if it is looked at.</summary>
    public Linear ValueProjection { get; }

    /// <summary>Output projection <c>W_o</c>: mixes the concatenated heads back into the model width.</summary>
    public Linear OutputProjection { get; }

    /// <summary>Width of the input and output: the model's residual-stream width.</summary>
    public int DModel { get; }

    /// <summary>Number of parallel attention heads.</summary>
    public int Heads { get; }

    /// <summary>Width of one head: <c>DModel / Heads</c>.</summary>
    public int HeadDim => DModel / Heads;

    /// <summary>True if the heads may look only at earlier positions (language modelling); see <see cref="Causal"/>.</summary>
    public bool Causal { get; }

    /// <param name="causal">
    /// True by default: position i may read positions 0 … i only. False gives every position the whole
    /// sequence — the encoder variant, useful for visualisation and for tests of what the mask does.
    /// </param>
    /// <param name="projectionInit">Initialisation of W_q, W_k and W_v; Xavier by default.</param>
    /// <param name="outputInit">
    /// Initialisation of W_o; Xavier by default. A Transformer block passes a smaller scale here: W_o writes
    /// into a residual stream (see <see cref="TransformerBlock"/>).
    /// </param>
    public MultiHeadAttention(
        int dModel,
        int heads,
        Random random,
        bool causal = true,
        Func<int, int, Random, Tensor>? projectionInit = null,
        Func<int, int, Random, Tensor>? outputInit = null,
        bool bias = true)
    {
        if (heads <= 0 || dModel <= 0 || dModel % heads != 0)
        {
            throw new ArgumentException($"MultiHeadAttention needs d_model divisible by the number of heads, got d_model {dModel} and {heads} heads.");
        }

        DModel = dModel;
        Heads = heads;
        Causal = causal;
        QueryProjection = new Linear(dModel, dModel, random, projectionInit, bias);
        KeyProjection = new Linear(dModel, dModel, random, projectionInit, bias);
        ValueProjection = new Linear(dModel, dModel, random, projectionInit, bias);
        OutputProjection = new Linear(dModel, dModel, random, outputInit, bias);
    }

    /// <summary>Applies attention to <paramref name="x"/> of shape <c>[batch, context, d_model]</c>; returns the same shape.</summary>
    public Tensor Forward(Tensor x) => ForwardWithWeights(x).Output;

    /// <summary>
    /// The same computation, also returning the attention weights of shape <c>[batch, heads, context, context]</c>
    /// for inspection and visualisation.
    /// </summary>
    public AttentionOutput ForwardWithWeights(Tensor x)
    {
        var (batch, context) = CheckInput(x);

        // Project once for all heads: each projection produces the queries/keys/values of all H heads side by side.
        var q = QueryProjection.Forward(x);   // [B, T, d_model]
        var k = KeyProjection.Forward(x);
        var v = ValueProjection.Forward(x);
        var q4 = HeadLayout.SplitHeads(q.Reshape(batch, context, Heads, HeadDim));   // [B, H, T, d_head]
        var k4 = HeadLayout.SplitHeads(k.Reshape(batch, context, Heads, HeadDim));
        var v4 = HeadLayout.SplitHeads(v.Reshape(batch, context, Heads, HeadDim));

        var result = ScaledDotProductAttention.ComputeChecked(q4, k4, v4, Causal);        // [B, H, T, d_head]
        return Project(result);
    }

    /// <summary>
    /// Prefill: computes q/k/v for every position of <paramref name="x"/>, stores k/v for the next
    /// tokens, and returns the ordinary causal attention output. Used once at the start of a
    /// generation, so the prompt is not recomputed once per generated character.
    /// </summary>
    internal Tensor Prefill(Tensor x, LayerKvCache cache)
    {
        var (batch, context) = CheckInput(x);
        if (batch != 1)
        {
            throw new ShapeException($"The KV cache currently supports batch 1, got batch {batch}.");
        }

        if (context > cache.Context)
        {
            throw new ShapeException($"A context of {context} tokens exceeds the cache capacity of {cache.Context}.");
        }

        var k = HeadLayout.SplitHeads(KeyProjection.Forward(x).Reshape(batch, context, Heads, HeadDim));
        var v = HeadLayout.SplitHeads(ValueProjection.Forward(x).Reshape(batch, context, Heads, HeadDim));
        CopyIntoCache(k, v, cache, 0, context);

        var q = HeadLayout.SplitHeads(QueryProjection.Forward(x).Reshape(batch, context, Heads, HeadDim));
        var result = ScaledDotProductAttention.ComputeChecked(q, k, v, Causal);
        return Project(result).Output;
    }

    /// <summary>
    /// Appends one position's keys and values to the cache, then lets its query attend to the whole
    /// cache. Returns the attention output for the new position, shape <c>[1, 1, d_model]</c>.
    /// </summary>
    internal Tensor Decode(Tensor x, LayerKvCache cache, int position)
    {
        var (batch, context) = CheckInput(x);
        if (batch != 1 || context != 1)
        {
            throw new ShapeException($"Cached decoding takes exactly one position, got {Format.Shape(x.Shape)}.");
        }

        if ((uint)position >= (uint)cache.Context)
        {
            throw new ShapeException($"Position {position} is outside a cache of {cache.Context} slots.");
        }

        var k = KeyProjection.Forward(x);
        var v = ValueProjection.Forward(x);
        var q = QueryProjection.Forward(x);
        for (var head = 0; head < Heads; head++)
        {
            var source = head * HeadDim;
            var destination = (head * cache.Context + position) * HeadDim;
            VectorMath.Copy(k.Data, source, cache.Keys, destination, HeadDim);
            VectorMath.Copy(v.Data, source, cache.Values, destination, HeadDim);
        }

        var length = position + 1;
        var scale = 1f / MathF.Sqrt(HeadDim);
        var output = new Tensor(1, 1, DModel);
        var scores = new float[length];
        for (var head = 0; head < Heads; head++)
        {
            var qOffset = head * HeadDim;
            var max = float.NegativeInfinity;
            for (var p = 0; p < length; p++)
            {
                var kOffset = (head * cache.Context + p) * HeadDim;
                var score = scale * VectorMath.Dot(q.Data.AsSpan(qOffset, HeadDim), cache.Keys.AsSpan(kOffset, HeadDim));
                scores[p] = score;
                if (score > max)
                {
                    max = score;
                }
            }

            var sum = 0f;
            for (var p = 0; p < length; p++)
            {
                var weight = MathF.Exp(scores[p] - max);
                scores[p] = weight;
                sum += weight;
            }

            var outOffset = head * HeadDim;
            for (var p = 0; p < length; p++)
            {
                var vOffset = (head * cache.Context + p) * HeadDim;
                VectorMath.AddScaled(
                    output.Data.AsSpan(outOffset, HeadDim),
                    cache.Values.AsSpan(vOffset, HeadDim),
                    scores[p] / sum);
            }
        }

        return OutputProjection.Forward(output);
    }

    private (int Batch, int Context) CheckInput(Tensor x)
    {
        if (x.Rank != 3)
        {
            throw new ShapeException($"MultiHeadAttention expects [batch, context, d_model], got {Format.Shape(x.Shape)}.");
        }

        if (x.Cols != DModel)
        {
            throw new ShapeException($"MultiHeadAttention expects inputs with {DModel} features, got {x.Describe()}.");
        }

        return (x.Shape[0], x.Shape[1]);
    }

    private AttentionOutput Project(AttentionOutput result)
    {
        var merged = HeadLayout.MergeHeads(result.Output);   // [B, T, d_model]
        return new AttentionOutput(OutputProjection.Forward(merged), result.AttentionWeights);
    }

    private void CopyIntoCache(Tensor k, Tensor v, LayerKvCache cache, int position, int count)
    {
        // k and v are [1, H, count, d_head]; the cache is [H, capacity, d_head]. The head is the
        // outer axis in both layouts, so each (head, position) vector is one contiguous copy.
        for (var head = 0; head < Heads; head++)
        {
            for (var t = 0; t < count; t++)
            {
                var source = (head * count + t) * HeadDim;
                var destination = (head * cache.Context + position + t) * HeadDim;
                VectorMath.Copy(k.Data, source, cache.Keys, destination, HeadDim);
                VectorMath.Copy(v.Data, source, cache.Values, destination, HeadDim);
            }
        }
    }

    public IReadOnlyList<Tensor> Parameters() =>
        [.. QueryProjection.Parameters(), .. KeyProjection.Parameters(), .. ValueProjection.Parameters(), .. OutputProjection.Parameters()];
}
