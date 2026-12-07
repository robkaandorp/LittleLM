namespace LittleLM.Core;

/// <summary>
/// Controls how <see cref="TensorMath.MatMul"/> executes.
/// </summary>
/// <param name="UseSimd">
/// False selects the original scalar inner loops. The result is useful as the "naive version"
/// in equivalence tests and before/after benchmarks.
/// </param>
/// <param name="MaxDegreeOfParallelism">
/// 1 forces single-threaded execution; a negative value uses the number of logical processors.
/// Values above 1 cap the worker count. The default is 1: M9 puts parallelism one level higher,
/// over whole batch rows, because many small matmuls on a thread pool do not compose into a
/// faster training step.
/// </param>
/// <param name="ParallelThreshold">
/// Minimum number of multiply-accumulate operations before row-parallel execution is attempted.
/// Small matrices are cheaper on one thread than on a thread pool.
/// </param>
public readonly record struct MatMulOptions(
    bool UseSimd = true,
    int MaxDegreeOfParallelism = 1,
    long ParallelThreshold = long.MaxValue)
{
    /// <summary>The default M9 kernel: SIMD on, one thread. The trainer adds batch-level parallelism.</summary>
    public static MatMulOptions Default => new();
}

/// <summary>
/// Linear-algebra style tensor operations: matrix multiplication, transposition, bias addition
/// and softmax. Unlike the elementwise operations on <see cref="Tensor"/> these change shape
/// or combine elements across positions. Every differentiable operation here also defines
/// its backward pass.
/// </summary>
public static class TensorMath
{
    /// <summary>
    /// Process-wide execution controls used by <see cref="MatMul(Tensor, Tensor)"/>. This exists
    /// for reproducible before/after measurements (benchmarks, the M9 experiment): the model code
    /// itself stays unchanged while the kernel choice changes.
    /// </summary>
    public static MatMulOptions ExecutionOptions { get; set; } = MatMulOptions.Default;

    /// <summary>The M7 kernel: scalar i-k-j with raw array indexing, for before/after comparisons.</summary>
    public static Tensor MatMulNaive(Tensor a, Tensor b)
    {
        if (b.Rank == 1 || a.Rank == 1)
        {
            // The fast paths for matrix·vector and vector·matrix were already in M7; this
            // benchmark mode changes only the general matrix/batched case.
            return MatMul(a, b, new MatMulOptions(UseSimd: false, MaxDegreeOfParallelism: 1));
        }

        Require(a.Cols == b.Rows, a, b);
        var leadingA = Leading(a);
        var leadingB = Leading(b);
        if (leadingA.Length > 0 && leadingB.Length > 0 && !leadingA.AsSpan().SequenceEqual(leadingB))
        {
            throw new ShapeException(
                $"Batch dimensions differ: {Format.Shape(a.Shape)} · {Format.Shape(b.Shape)}.");
        }

        var sharedA = leadingA.Length == 0;
        var sharedB = leadingB.Length == 0;
        var batchShape = leadingA.Length >= leadingB.Length ? leadingA : leadingB;
        var m = a.Rows;
        var k = a.Cols;
        var n = b.Cols;
        var batches = batchShape.Length == 0 ? 1 : batchShape.Aggregate(1, (p, d) => p * d);
        var c = new Tensor(batchShape.Append(m).Append(n).ToArray());
        var aData = a.Data;
        var bData = b.Data;
        var cData = c.Data;
        for (var batch = 0; batch < batches; batch++)
        {
            var a0 = sharedA ? 0 : batch * m * k;
            var b0 = sharedB ? 0 : batch * k * n;
            var c0 = batch * m * n;
            for (var i = 0; i < m; i++)
            {
                var aRow = a0 + i * k;
                var cRow = c0 + i * n;
                for (var kk = 0; kk < k; kk++)
                {
                    var alpha = aData[aRow + kk];
                    var bRow = b0 + kk * n;
                    for (var j = 0; j < n; j++)
                    {
                        cData[cRow + j] += alpha * bData[bRow + j];
                    }
                }
            }
        }

        return c;
    }

    /// <summary>
    /// Matrix multiplication — the operation behind every layer of a neural network.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Each output element is a dot product: <c>C[i, j] = Σₖ A[i, k] · B[k, j]</c>. The inner
    /// dimension (columns of A, rows of B) must match and is summed away.
    /// </para>
    /// <para>
    /// Supported shapes (leading dimensions are treated as independent batches and must match):
    /// <list type="bullet">
    /// <item><c>[m, k] · [k, n] → [m, n]</c> — the classic case.</item>
    /// <item><c>[…, m, k] · [k] → […, m]</c> — matrix times vector.</item>
    /// <item><c>[k] · […, k, n] → […, n]</c> — vector times matrix.</item>
    /// <item><c>[b, m, k] · [b, k, n] → [b, m, n]</c> — batched; attention in M5 needs this.</item>
    /// <item><c>[b, m, k] · [k, n] → [b, m, n]</c> — a batch times one shared matrix (every layer does this).</item>
    /// </list>
    /// </para>
    /// <para>
    /// The loop order is <c>i, k, j</c> rather than the textbook <c>i, j, k</c>, so that the
    /// innermost loop walks along contiguous memory in both B and C. In the M9 kernel that
    /// inner loop is a vectorised <c>C[j] += alpha · B[j]</c> (<see cref="VectorMath.AddScaled"/>),
    /// and independent rows/batches are distributed over cores when there is enough work to
    /// justify it (<see cref="MatMulOptions.ParallelThreshold"/>).
    /// </para>
    /// <para>
    /// <b>Numerical compatibility.</b> SIMD changes accumulation order, and float32 addition is
    /// not associative. Results agree with the scalar kernel within a small tolerance; they are
    /// not required to be bit-identical. Set <see cref="MatMulOptions.UseSimd"/> to false to get
    /// the original scalar path.
    /// </para>
    /// <para>
    /// <b>Backward pass.</b> Since <c>C = A·B</c>, the gradients are <c>∂L/∂A = ∂L/∂C · Bᵀ</c> and
    /// <c>∂L/∂B = Aᵀ · ∂L/∂C</c>. A shared matrix (used by every batch) receives the sum of its
    /// batches' contributions.
    /// </para>
    /// </remarks>
    public static Tensor MatMul(Tensor a, Tensor b) => MatMul(a, b, ExecutionOptions);

    /// <summary>Matrix multiplication with explicit kernel and parallelism controls (M9).</summary>
    public static Tensor MatMul(Tensor a, Tensor b, MatMulOptions options)
    {
        if (a.Rank == 1 && b.Rank == 1)
        {
            throw new ShapeException("MatMul of two vectors is a dot product; use TensorMath.Dot instead.");
        }

        var result = MatMulForward(a, b, options);
        return Tensor.Track(result, [a, b], static (self, x, y) => MatMulBackward(self.Grad!, x, y));
    }

    private static Tensor MatMulForward(Tensor a, Tensor b, MatMulOptions options)
    {
        if (b.Rank == 1)
        {
            // […, m, k] · [k] → […, m]
            Require(a.Cols == b.Length, a, b);
            var outShape = Leading(a).Append(a.Rows).ToArray();
            var result = new Tensor(outShape);
            var m = a.Rows;
            var k = a.Cols;
            var batchCount = a.Length / (m * k);
            var aSpan = a.Data.AsSpan();
            var bSpan = b.Data.AsSpan();
            var dot = options.UseSimd ? (Func<ReadOnlySpan<float>, ReadOnlySpan<float>, float>)VectorMath.Dot : VectorMath.ScalarDot;
            for (var batch = 0; batch < batchCount; batch++)
            {
                var aOffset = batch * m * k;
                var cOffset = batch * m;
                for (var i = 0; i < m; i++)
                {
                    var row = aSpan.Slice(aOffset + i * k, k);
                    result.Data[cOffset + i] = dot(row, bSpan);
                }
            }

            return result;
        }

        if (a.Rank == 1)
        {
            // [k] · […, k, n] → […, n]
            Require(b.Rows == a.Length, a, b);
            var n = b.Cols;
            var k = b.Rows;
            var batchCount = b.Length / (k * n);
            var outShape = Leading(b).Append(n).ToArray();
            var result = new Tensor(outShape);
            for (var batch = 0; batch < batchCount; batch++)
            {
                var bOffset = batch * k * n;
                for (var j = 0; j < n; j++)
                {
                    var sum = 0f;
                    for (var kk = 0; kk < k; kk++)
                    {
                        sum += a.Data[kk] * b.Data[bOffset + kk * n + j];
                    }

                    result.Data[batch * n + j] = sum;
                }
            }

            return result;
        }

        // General case: both rank ≥ 2. Leading dimensions are batches. Either side may be a plain
        // 2-D matrix, which is then shared by every batch of the other side — this is the everyday
        // case of a batch of inputs times one weight matrix. Otherwise the batch shapes must match.
        Require(a.Cols == b.Rows, a, b);
        var leadingA = Leading(a);
        var leadingB = Leading(b);
        if (leadingA.Length > 0 && leadingB.Length > 0 && !leadingA.AsSpan().SequenceEqual(leadingB))
        {
            throw new ShapeException(
                $"Batch dimensions differ: {Format.Shape(a.Shape)} · {Format.Shape(b.Shape)}.");
        }

        var sharedA = leadingA.Length == 0;   // a is a single matrix used for every batch
        var sharedB = leadingB.Length == 0;   // b is a single matrix used for every batch
        var batchShape = leadingA.Length >= leadingB.Length ? leadingA : leadingB;

        var mm = a.Rows;
        var kk2 = a.Cols;
        var nn = b.Cols;
        var batchCountAll = batchShape.Length == 0 ? 1 : batchShape.Aggregate(1, (p, d) => p * d);
        var outShape2 = batchShape.Append(mm).Append(nn).ToArray();
        var c = new Tensor(outShape2);
        var aData = a.Data;
        var bData = b.Data;
        var cData = c.Data;
        var work = batchCountAll * (long)mm * kk2 * nn;
        var degree = options.MaxDegreeOfParallelism < 0 ? Environment.ProcessorCount : options.MaxDegreeOfParallelism;
        var rowCount = batchCountAll * mm;
        var parallel = degree > 1 && rowCount > 1 && work >= options.ParallelThreshold;

        if (parallel)
        {
            // One row of C per work item: rows never write to the same output cells, so this is
            // safe without locks. Each item still walks its row of A and all of B.
            Parallel.For(0, rowCount, new ParallelOptions { MaxDegreeOfParallelism = degree }, row =>
                ComputeRow(row, mm, nn, kk2, sharedA, sharedB, aData, bData, cData, options.UseSimd));
        }
        else
        {
            for (var row = 0; row < rowCount; row++)
            {
                ComputeRow(row, mm, nn, kk2, sharedA, sharedB, aData, bData, cData, options.UseSimd);
            }
        }

        return c;
    }

    /// <summary>Computes one contiguous row of the output matrix. <paramref name="row"/> is flattened over batches and i.</summary>
    private static void ComputeRow(
        int row, int mm, int nn, int kk, bool sharedA, bool sharedB,
        float[] aData, float[] bData, float[] cData, bool useSimd)
    {
        var batch = row / mm;
        var i = row - batch * mm;
        var a0 = sharedA ? 0 : batch * mm * kk;
        var b0 = sharedB ? 0 : batch * kk * nn;
        var c0 = batch * mm * nn;
        var aRow = a0 + i * kk;
        var cRow = c0 + i * nn;
        var cSpan = cData.AsSpan(cRow, nn);
        for (var k = 0; k < kk; k++)
        {
            var alpha = aData[aRow + k];
            var bSpan = bData.AsSpan(b0 + k * nn, nn);
            if (useSimd)
            {
                VectorMath.AddScaled(cSpan, bSpan, alpha);
            }
            else
            {
                VectorMath.ScalarAddScaled(cSpan, bSpan, alpha);
            }
        }
    }

    /// <summary>
    /// ∂L/∂A = ∂L/∂C · Bᵀ and ∂L/∂B = Aᵀ · ∂L/∂C, written out for each supported shape.
    /// Uses the forward MatMul to do the work; Backward() runs under NoGrad so nothing is recorded.
    /// </summary>
    private static void MatMulBackward(Tensor g, Tensor a, Tensor b)
    {
        if (b.Rank == 1)
        {
            // y_r = Σ_i a[r, i]·b[i].  ∂L/∂a[r, i] = g[r]·b[i];  ∂L/∂b[i] = Σ_r a[r, i]·g[r].
            var rows = a.RowCount;
            var a2 = a.Reshape(rows, b.Length);

            if (a.RequiresGrad)
            {
                a.AddGrad(MatMul(g.Reshape(rows, 1), b.Reshape(1, b.Length)).Reshape(a.Shape.ToArray()));
            }

            if (b.RequiresGrad)
            {
                b.AddGrad(MatMul(Transpose(a2), g.Reshape(rows)));
            }

            return;
        }

        if (a.Rank == 1)
        {
            // y_j = Σ_i a[i]·b[i, j].  ∂L/∂a[i] = Σ_j g[j]·b[i, j];  ∂L/∂b[i, j] = a[i]·g[j].
            var k = a.Length;
            var n = b.Cols;
            var vecBatches = b.Length / (k * n);
            var g2 = g.Reshape(vecBatches, n);

            if (a.RequiresGrad)
            {
                // Σ_j g_j·b[i, j] is g_b · B_bᵀ: a [1, n] matrix times an [n, k] matrix, summed over batches.
                var da = new Tensor(1, k);
                for (var batch = 0; batch < vecBatches; batch++)
                {
                    da = da + MatMul(g2.Block(batch, 1, n), Transpose(b.Block(batch, k, n)));
                }

                a.AddGrad(da.Sum(0));
            }

            if (b.RequiresGrad)
            {
                var db = new Tensor(b.Shape.ToArray());
                for (var batch = 0; batch < vecBatches; batch++)
                {
                    var outer = MatMul(a.Reshape(k, 1), g2.Block(batch, 1, n));   // outer product a ⊗ g_b
                    Array.Copy(outer.Data, 0, db.Data, batch * k * n, outer.Length);
                }

                b.AddGrad(db);
            }

            return;
        }

        // General case.
        var m = a.Rows;
        var kk = a.Cols;
        var nn = b.Cols;
        var sharedA = a.Rank == 2;
        var sharedB = b.Rank == 2;
        var batchShape = a.Rank >= b.Rank ? Leading(a) : Leading(b);
        var batches = batchShape.Length == 0 ? 1 : batchShape.Aggregate(1, (p, d) => p * d);
        var gRows = g.Reshape(batches * m, nn);

        if (a.RequiresGrad)
        {
            if (sharedB)
            {
                // Every batch uses the same B, so the flattened 2-D product covers all batches at once.
                a.AddGrad(MatMul(gRows, Transpose(b)).Reshape(a.Shape.ToArray()));
            }
            else if (sharedA)
            {
                // A is shared across batches: its gradient is the sum over batches of g_b · B_bᵀ.
                var da = new Tensor(m, kk);
                for (var batch = 0; batch < batches; batch++)
                {
                    da = da + MatMul(gRows.Block(batch, m, nn), Transpose(b.Block(batch, kk, nn)));
                }

                a.AddGrad(da);
            }
            else
            {
                var da = new Tensor(a.Shape.ToArray());
                for (var batch = 0; batch < batches; batch++)
                {
                    var block = MatMul(gRows.Block(batch, m, nn), Transpose(b.Block(batch, kk, nn)));
                    Array.Copy(block.Data, 0, da.Data, batch * m * kk, block.Length);
                }

                a.AddGrad(da);
            }
        }

        if (b.RequiresGrad)
        {
            if (sharedB)
            {
                // B is shared across batches: its gradient is the sum over batches of A_bᵀ · g_b,
                // which a single 2-D product over the flattened batches computes in one go.
                var a2 = sharedA ? a : a.Reshape(batches * m, kk);
                b.AddGrad(MatMul(Transpose(a2), gRows));
            }
            else
            {
                // B is batched: each batch has its own gradient A_(b)ᵀ · g_b. A is either batched
                // (use its block) or shared (the same matrix for every batch).
                var db = new Tensor(b.Shape.ToArray());
                for (var batch = 0; batch < batches; batch++)
                {
                    var aBatch = sharedA ? a : a.Block(batch, m, kk);
                    var block = MatMul(Transpose(aBatch), gRows.Block(batch, m, nn));
                    Array.Copy(block.Data, 0, db.Data, batch * kk * nn, block.Length);
                }

                b.AddGrad(db);
            }
        }
    }

    /// <summary>
    /// A copy of one batch of a tensor whose last two dimensions are <paramref name="rows"/> × <paramref name="cols"/>.
    /// Used only by backward passes; a copy is fine there and keeps the code obvious.
    /// </summary>
    private static Tensor Block(this Tensor t, int batch, int rows, int cols)
    {
        var start = batch * rows * cols;
        var data = new float[rows * cols];
        Array.Copy(t.Data, start, data, 0, data.Length);
        return new Tensor([rows, cols], data);
    }

    /// <summary>Dot product of two vectors, as a tensor of shape [1].</summary>
    public static Tensor Dot(Tensor a, Tensor b)
    {
        Require(a.Rank == 1 && b.Rank == 1, a, b, "Dot needs two vectors");
        if (a.Length != b.Length)
        {
            throw new ShapeException($"Dot: length {a.Length} vs {b.Length}.");
        }

        return MatMul(a.Reshape(1, a.Length), b).Reshape(1);   // tracked through MatMul
    }

    /// <summary>
    /// Transposes a 2-D matrix: rows become columns. <c>A[i, j]</c> becomes <c>result[j, i]</c>.
    /// The gradient of a transpose is the transpose of the gradient.
    /// </summary>
    public static Tensor Transpose(Tensor a)
    {
        if (a.Rank != 2)
        {
            throw new ShapeException($"Transpose needs a rank-2 tensor, got rank {a.Rank} ({Format.Shape(a.Shape)}).");
        }

        var rows = a.Rows;
        var cols = a.Cols;
        var result = new Tensor(cols, rows);
        for (var i = 0; i < rows; i++)
        {
            for (var j = 0; j < cols; j++)
            {
                result[j, i] = a[i, j];
            }
        }

        return Tensor.Track(result, [a], static (self, x) => x.AddGrad(Transpose(self.Grad!)));
    }

    /// <summary>
    /// Swaps two axes of a tensor — the general transpose. For a 2-D tensor <c>Transpose(t, 0, 1)</c>
    /// is the ordinary transpose above; attention (M5) uses it on 4-D tensors, e.g. to turn a batch of
    /// key matrices <c>[B, H, T, d]</c> into <c>[B, H, d, T]</c> so that <c>q · kᵀ</c> is a matmul.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The result has the two dimensions exchanged and <c>result[…, i, …, j, …] = t[…, j, …, i, …]</c>
    /// with i at <paramref name="axisA"/> and j at <paramref name="axisB"/>. It is a full copy, not a
    /// view: LittleLM tensors are dense row-major arrays, which is what keeps every later loop simple.
    /// </para>
    /// <para>
    /// <b>Backward pass.</b> Swapping axes twice is the identity, so the incoming gradient is swapped
    /// back the same way.
    /// </para>
    /// </remarks>
    public static Tensor Transpose(Tensor a, int axisA, int axisB)
    {
        if ((uint)axisA >= (uint)a.Rank || (uint)axisB >= (uint)a.Rank || axisA == axisB)
        {
            throw new ShapeException($"Transpose: axes {axisA} and {axisB} must be distinct and in 0..{a.Rank - 1} for rank {a.Rank}.");
        }

        var inShape = a.Shape;
        var outShape = new int[a.Rank];
        for (var d = 0; d < a.Rank; d++)
        {
            outShape[d] = inShape[d == axisA ? axisB : d == axisB ? axisA : d];
        }

        var result = new Tensor(outShape);
        var inStrides = a.Strides;
        var outStrides = result.Strides;
        for (var flat = 0; flat < result.Length; flat++)
        {
            // Decode the flat output index into a multi-index, then look up where that element lives in
            // the input: output dimension d *is* input dimension swap(d), so it uses that dimension's stride.
            var rest = flat;
            var offset = 0;
            for (var d = 0; d < a.Rank; d++)
            {
                var index = rest / outStrides[d];
                rest -= index * outStrides[d];
                offset += index * inStrides[d == axisA ? axisB : d == axisB ? axisA : d];
            }

            result.Data[flat] = a.Data[offset];
        }

        return Tensor.Track(result, [a], (self, x) => x.AddGrad(Transpose(self.Grad!, axisA, axisB)));
    }

    /// <summary>
    /// Applies the <b>causal mask</b> to attention scores: every entry with a key position after the
    /// query position (<c>j &gt; i</c> for an entry <c>[…, i, j]</c>) is replaced by −∞, so that the
    /// softmax that follows turns it into exactly 0. Position i can only look at positions 0 … i.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Why −∞ rather than a large negative number: <c>exp(−∞) = 0</c> exactly, whatever the scale of
    /// the scores, whereas <c>exp(−1e9)</c> would also be 0 in float32 but only because the number
    /// is huge — a finite constant is a magic number that must be chosen relative to the scores.
    /// </para>
    /// <para>
    /// The scores may have any number of leading batch dimensions (none, batch, batch × heads); the last
    /// two must be square. Row i always keeps its own diagonal entry, so a row is never entirely −∞
    /// and the softmax stays finite.
    /// </para>
    /// <para>
    /// <b>Backward pass.</b> A masked score no longer influences the output at all, so its gradient is 0;
    /// the kept (lower-triangle) entries pass their gradient through unchanged.
    /// </para>
    /// </remarks>
    public static Tensor ApplyCausalMask(Tensor scores)
    {
        if (scores.Rank < 2 || scores.Rows != scores.Cols)
        {
            throw new ShapeException($"The causal mask needs square score matrices [..., n, n], got {Format.Shape(scores.Shape)}.");
        }

        return Tensor.Track(Triangle(scores, float.NegativeInfinity), [scores], static (self, x) => x.AddGrad(Triangle(self.Grad!, 0f)));
    }

    /// <summary>A copy of <paramref name="x"/>/> with every entry above the diagonal (key index &gt; query index) set to <paramref name="value"/>.</summary>
    private static Tensor Triangle(Tensor x, float value)
    {
        var result = new Tensor(x.Shape.ToArray());
        var n = x.Cols;
        for (var start = 0; start < x.Length; start += n)
        {
            var query = (start / n) % n;   // row index within this matrix = the query position
            Array.Copy(x.Data, start, result.Data, start, query + 1);
            for (var key = query + 1; key < n; key++)
            {
                result.Data[start + key] = value;
            }
        }

        return result;
    }

    /// <summary>
    /// Adds a vector to every row of a matrix (or every last-axis slice of a higher-rank tensor).
    /// This is how a bias is applied in a linear layer: <c>y = x·W + b</c>, where b is shared by
    /// every row. It is explicit rather than implicit broadcasting so that shape mistakes are caught.
    /// </summary>
    public static Tensor AddToRows(Tensor x, Tensor bias)
    {
        if (x.Rank < 1)
        {
            throw new ShapeException("AddToRows needs a tensor of rank ≥ 1.");
        }

        if (bias.Rank != 1 || bias.Length != x.Cols)
        {
            throw new ShapeException(
                $"AddToRows: bias must be a vector of length {x.Cols}, got {Format.Shape(bias.Shape)}.");
        }

        var result = new Tensor(x.Shape.ToArray());
        var cols = x.Cols;
        for (var start = 0; start < x.Length; start += cols)
        {
            for (var j = 0; j < cols; j++)
            {
                result.Data[start + j] = x.Data[start + j] + bias.Data[j];
            }
        }

        // ∂L/∂x = g (unchanged). The bias is used by every row, so ∂L/∂bias = Σ_rows g.
        return Tensor.Track(result, [x, bias], static (self, xx, bb) =>
        {
            xx.AddGrad(self.Grad!);
            if (bb.RequiresGrad)
            {
                bb.AddGrad(self.Grad!.Reshape(xx.RowCount, xx.Cols).Sum(0));
            }
        });
    }

    /// <summary>
    /// Numerically stable softmax over the last axis: <c>softmax(x)_i = exp(x_i) / Σ exp(x_j)</c>.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Subtracting the row maximum before exponentiating leaves the result unchanged
    /// (the factor cancels) but keeps the largest exponent at 0, so <c>exp</c> never overflows.
    /// Without this, <c>softmax([1000, 1000, 1000])</c> would be <c>[NaN, NaN, NaN]</c>.
    /// </para>
    /// <para>
    /// <b>Backward pass.</b> With <c>p = softmax(x)</c> and incoming gradient <c>g</c>:
    /// <c>∂L/∂x_i = p_i · (g_i − Σ_j g_j p_j)</c>. The subtraction is the softmax's own
    /// "normalisation" leaking into the derivative: raising one logit lowers all the others.
    /// </para>
    /// </remarks>
    public static Tensor Softmax(Tensor x)
    {
        var result = new Tensor(x.Shape.ToArray());
        var cols = x.Cols;
        for (var start = 0; start < x.Length; start += cols)
        {
            var row = x.Data.AsSpan(start, cols);
            var max = float.NegativeInfinity;
            foreach (var v in row)
            {
                if (v > max)
                {
                    max = v;
                }
            }

            var sum = 0f;
            for (var j = 0; j < cols; j++)
            {
                var e = MathF.Exp(row[j] - max);
                result.Data[start + j] = e;
                sum += e;
            }

            for (var j = 0; j < cols; j++)
            {
                result.Data[start + j] /= sum;
            }
        }

        return Tensor.Track(result, [x], static (self, xx) =>
        {
            var g = self.Grad!;
            var p = self;             // the output of the forward pass is p itself
            var dx = new Tensor(p.Shape.ToArray());
            var d = p.Cols;
            for (var start = 0; start < p.Length; start += d)
            {
                var dot = 0f;
                for (var j = 0; j < d; j++)
                {
                    dot += g.Data[start + j] * p.Data[start + j];
                }

                for (var j = 0; j < d; j++)
                {
                    dx.Data[start + j] = p.Data[start + j] * (g.Data[start + j] - dot);
                }
            }

            xx.AddGrad(dx);
        });
    }

    /// <summary>
    /// One-hot encoding: a <c>[n, classes]</c> matrix with a 1 in column <c>ids[i]</c> of row i and
    /// zeros elsewhere. This is the "input" for which an embedding lookup is a linear layer.
    /// Not differentiable (ids are integers); used for explanation and for targets.
    /// </summary>
    public static Tensor OneHot(ReadOnlySpan<int> ids, int classes)
    {
        var result = new Tensor(ids.Length, classes);
        for (var i = 0; i < ids.Length; i++)
        {
            var id = ids[i];
            if ((uint)id >= (uint)classes)
            {
                throw new ShapeException($"OneHot: index {id} is outside {classes} classes.");
            }

            result.Data[i * classes + id] = 1f;
        }

        return result;
    }

    private static int[] Leading(Tensor t)
    {
        var leading = new int[t.Rank - 2];
        for (var i = 0; i < leading.Length; i++)
        {
            leading[i] = t.Shape[i];
        }

        return leading;
    }

    private static void Require(bool condition, Tensor a, Tensor b, string what = "MatMul")
    {
        if (!condition)
        {
            throw new ShapeException($"{what}: incompatible shapes {Format.Shape(a.Shape)} and {Format.Shape(b.Shape)}.");
        }
    }
}
