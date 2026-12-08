namespace LittleLM.Core;

/// <summary>
/// A learned lookup table: <c>Table[v, d]</c> holds one vector of length <see cref="Dim"/> for each
/// of the <see cref="VocabSize"/> tokens. Looking up a token copies its row.
/// </summary>
/// <remarks>
/// <para>
/// <b>Lookup is a linear layer in disguise.</b> Multiplying a one-hot vector (1 at the token's
/// position, 0 elsewhere) by the table selects exactly that row: <c>onehot(v) · Table = Table[v]</c>.
/// So an embedding is a dense layer whose input is a one-hot vector — and that is exactly what the
/// <see cref="ForwardAsOneHot"/> variant computes, so the two can be compared (they are identical).
/// </para>
/// <para>
/// <b>Backward pass.</b> A gather's transpose is a scatter-add: every position that used row v
/// adds its gradient to <c>∂L/∂Table[v]</c>. A token that appears many times collects many contributions.
/// </para>
/// </remarks>
public sealed class Embedding : IParameterized
{
    public Tensor Table { get; }

    public int VocabSize { get; }

    public int Dim { get; }

    /// <summary>Creates a table of Gaussian noise with standard deviation <paramref name="std"/> (GPT-2 uses 0.02).</summary>
    public Embedding(int vocabSize, int dim, Random random, float std = 0.02f)
    {
        Table = Init.Normal([vocabSize, dim], random, std).RequireGrad();
        VocabSize = vocabSize;
        Dim = dim;
    }

    /// <summary>Wraps an existing table (for tests and for loading a trained model).</summary>
    public Embedding(Tensor table)
    {
        if (table.Rank != 2)
        {
            throw new ShapeException($"An embedding table must be rank 2 [vocab, dim], got {table.Describe()}.");
        }

        Table = table.RequireGrad();
        VocabSize = table.Rows;
        Dim = table.Cols;
    }

    /// <summary>
    /// Looks up <paramref name="ids"/> (one per position, row-major) and returns them shaped as
    /// <paramref name="shape"/> + <c>[Dim]</c>: <c>[T, Dim]</c> for a sequence, <c>[B, T, Dim]</c> for a batch.
    /// </summary>
    public Tensor Forward(ReadOnlySpan<int> ids, params int[] shape)
    {
        return Gather(Table, ids, shape);
    }

    /// <summary>
    /// The same result computed the slow, explicit way: <c>OneHot(ids) · Table</c>. Provided so that
    /// the "lookup = one-hot times matrix" claim can be verified and understood, not used in a model.
    /// </summary>
    public Tensor ForwardAsOneHot(ReadOnlySpan<int> ids)
    {
        return TensorMath.MatMul(TensorMath.OneHot(ids, VocabSize), Table);
    }

    public IReadOnlyList<Tensor> Parameters() => [Table];

    /// <summary>
    /// <c>result[..., :] = Table[ids[i]]</c>, with <paramref name="ids"/> validated against the table.
    /// </summary>
    internal static Tensor Gather(Tensor table, ReadOnlySpan<int> ids, int[] shape)
    {
        var dim = table.Cols;
        var vocab = table.Rows;
        var length = 1;
        foreach (var d in shape)
        {
            length = checked(length * d);
        }

        if (length != ids.Length)
        {
            throw new ShapeException($"Gather: {ids.Length} indices cannot fill shape {Format.Shape(shape)}.");
        }

        var outShape = new int[shape.Length + 1];
        shape.CopyTo(outShape, 0);
        outShape[^1] = dim;

        var indices = ids.ToArray();   // a span cannot be captured by the closure below
        var result = new Tensor(outShape);
        for (var i = 0; i < indices.Length; i++)
        {
            var id = indices[i];
            if ((uint)id >= (uint)vocab)
            {
                throw new ShapeException($"Gather: index {id} is outside a table of {vocab} rows.");
            }

            Array.Copy(table.Data, id * dim, result.Data, i * dim, dim);
        }

        return Tensor.Track(result, [table], (self, t) =>
        {
            // Scatter-add: every position hands its gradient to the row it looked up.
            var g = self.Grad!;
            var dTable = new Tensor(t.Shape.ToArray());
            for (var i = 0; i < indices.Length; i++)
            {
                var row = indices[i] * dim;
                var from = i * dim;
                for (var j = 0; j < dim; j++)
                {
                    dTable.Data[row + j] += g.Data[from + j];
                }
            }

            t.AddGrad(dTable);
        });
    }
}

/// <summary>
/// Learned positional embeddings: a second table with one row per position in the context.
/// Row t is added to the embedding of whatever token sits at position t.
/// </summary>
/// <remarks>
/// Token embeddings say *what*; positional embeddings say *where*. Without them a Transformer
/// would be order-blind: every layer processes positions independently and identically, so
/// shuffling the input would shuffle nothing in the output's per-position view — the model could
/// not tell "cat sat" from "sat cat". This class makes the "where" learnable.
/// </remarks>
public sealed class PositionalEmbedding : IParameterized
{
    public Embedding Table { get; }

    /// <summary>Maximum context length: positions beyond this cannot be represented.</summary>
    public int MaxLength => Table.VocabSize;

    public int Dim => Table.Dim;

    /// <param name="std">Initial noise width; see <see cref="Embedding(int, int, Random, float)"/>.</param>
    public PositionalEmbedding(int maxLength, int dim, Random random, float std = 0.02f)
    {
        Table = new Embedding(maxLength, dim, random, std);
    }

    /// <summary>
    /// Position vectors for <paramref name="length"/> positions, replicated across <paramref name="batchShape"/>:
    /// returns shape <c>batchShape + [length, Dim]</c>. With an empty batch shape the result is <c>[length, Dim]</c>.
    /// </summary>
    public Tensor Forward(int length, params int[] batchShape) => ForwardRange(0, length, batchShape);

    /// <summary>
    /// Position vectors for the half-open slot range <c>[start, start + count)</c>, replicated across
    /// <paramref name="batchShape"/>. Generation uses this to add the absolute position of the one new
    /// token during cached decoding; the ordinary forward pass always starts at slot 0.
    /// </summary>
    public Tensor ForwardRange(int start, int count, params int[] batchShape)
    {
        if (start < 0 || count < 0 || start + count > MaxLength)
        {
            throw new ShapeException($"Positions [{start}, {start + count}) exceed the table of {MaxLength} rows.");
        }
        var batches = 1;
        foreach (var d in batchShape)
        {
            batches *= d;
        }

        // ids = [start, start + 1, …, start + count − 1] repeated once per batch element.
        var ids = new int[count * batches];
        for (var b = 0; b < batches; b++)
        {
            for (var t = 0; t < count; t++)
            {
                ids[b * count + t] = start + t;
            }
        }

        var shape = new int[batchShape.Length + 1];
        batchShape.CopyTo(shape, 0);
        shape[^1] = count;

        return Embedding.Gather(Table.Table, ids, shape);
    }

    public IReadOnlyList<Tensor> Parameters() => Table.Parameters();
}
