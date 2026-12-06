namespace LittleLM.Core;

/// <summary>
/// Linear-algebra style tensor operations: matrix multiplication, transposition, bias addition
/// and softmax. Unlike the elementwise operations on <see cref="Tensor"/> these change shape
/// or combine elements across positions. Every differentiable operation here also defines
/// its backward pass.
/// </summary>
public static class TensorMath
{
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
    /// The loops are deliberately plain. The one refinement is the loop order: instead of the
    /// textbook <c>i, j, k</c>, we iterate <c>i, k, j</c> so that the innermost loop walks along
    /// contiguous memory in both B and C. That single change is several times faster on real
    /// hardware and costs nothing in clarity. M9 measures it properly.
    /// </para>
    /// <para>
    /// <b>Backward pass.</b> Since <c>C = A·B</c>, the gradients are <c>∂L/∂A = ∂L/∂C · Bᵀ</c> and
    /// <c>∂L/∂B = Aᵀ · ∂L/∂C</c>. A shared matrix (used by every batch) receives the sum of its
    /// batches' contributions.
    /// </para>
    /// </remarks>
    public static Tensor MatMul(Tensor a, Tensor b)
    {
        if (a.Rank == 1 && b.Rank == 1)
        {
            throw new ShapeException("MatMul of two vectors is a dot product; use TensorMath.Dot instead.");
        }

        var result = MatMulForward(a, b);
        return Tensor.Track(result, [a, b], static (self, x, y) => MatMulBackward(self.Grad!, x, y));
    }

    private static Tensor MatMulForward(Tensor a, Tensor b)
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
            for (var batch = 0; batch < batchCount; batch++)
            {
                var aOffset = batch * m * k;
                var cOffset = batch * m;
                for (var i = 0; i < m; i++)
                {
                    var row = aSpan.Slice(aOffset + i * k, k);
                    result.Data[cOffset + i] = VectorMath.Dot(row, bSpan);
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
        for (var batch = 0; batch < batchCountAll; batch++)
        {
            var a0 = sharedA ? 0 : batch * mm * kk2;
            var b0 = sharedB ? 0 : batch * kk2 * nn;
            var c0 = batch * mm * nn;
            for (var i = 0; i < mm; i++)
            {
                var aRow = a0 + i * kk2;
                var cRow = c0 + i * nn;
                for (var k = 0; k < kk2; k++)
                {
                    var alpha = aData[aRow + k];
                    var bRow = b0 + k * nn;
                    for (var j = 0; j < nn; j++)
                    {
                        cData[cRow + j] += alpha * bData[bRow + j];
                    }
                }
            }
        }

        return c;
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
