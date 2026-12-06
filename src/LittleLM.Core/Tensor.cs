namespace LittleLM.Core;

/// <summary>
/// A shape error: two tensors that an operation expected to be compatible are not.
/// The message always names both shapes so the bug is obvious at the call site.
/// </summary>
public sealed class ShapeException : ArgumentException
{
    public ShapeException(string message) : base(message) { }
}

/// <summary>
/// A tensor: a flat <see cref="float"/> array plus a shape, interpreted in row-major order.
/// Gradient tracking lives in the partial class <c>Tensor.Autograd.cs</c>.
/// </summary>
/// <remarks>
/// <para>
/// This is the only data structure in LittleLM. Everything a language model does — embeddings,
/// attention scores, weights, gradients — is a <see cref="Tensor"/>, and every layer is a
/// composition of the operations defined here and in <see cref="TensorMath"/>.
/// </para>
/// <para>
/// <b>Row-major</b> means the last index varies fastest: for shape <c>(rows, cols)</c>,
/// element <c>[i, j]</c> lives at <c>Data[i * cols + j]</c>. The same idea generalises to any rank
/// through strides: stride[i] is how many elements to skip to advance index i by one.
/// </para>
/// <para>
/// Shapes are validated at every operation. Mismatched shapes raise <see cref="ShapeException"/>;
/// there is no implicit broadcasting. When we need to add a vector to every row of a matrix
/// (the classic bias add), that is an explicit, named operation: <see cref="TensorMath.AddToRows"/>.
/// </para>
/// </remarks>
public sealed partial class Tensor
{
    private readonly int[] _shape;
    private readonly int[] _strides;

    /// <summary>Creates a zero-filled tensor of the given shape.</summary>
    public Tensor(params int[] shape)
        : this(shape, new float[CheckedLength(shape)])
    {
    }

    /// <summary>Wraps an existing flat array of the given shape. The array is stored by reference, not copied.</summary>
    public Tensor(int[] shape, float[] data)
    {
        Length = CheckedLength(shape);
        if (data.Length != Length)
        {
            throw new ShapeException(
                $"Data length {data.Length} does not match shape {Format.Shape(shape)} (needs {Length}).");
        }

        _shape = (int[])shape.Clone();
        Data = data;
        _strides = StridesOf(_shape);
    }

    /// <summary>The flat backing array, row-major. Length equals <see cref="Length"/>.</summary>
    public float[] Data { get; }

    /// <summary>The number of elements: the product of <see cref="Shape"/>.</summary>
    public int Length { get; }

    /// <summary>The dimensions, e.g. <c>[2, 3]</c> for a 2×3 matrix.</summary>
    public ReadOnlySpan<int> Shape => _shape;

    /// <summary>The number of dimensions. Always at least 1: LittleLM has no rank-0 tensors.</summary>
    public int Rank => _shape.Length;

    /// <summary>The size of the second-to-last dimension (the "row" count of a 2-D matrix).</summary>
    public int Rows => Rank >= 2 ? _shape[^2] : throw new ShapeException($"Rows is undefined for a rank-{Rank} tensor.");

    /// <summary>The size of the last dimension: the "column" or feature count.</summary>
    public int Cols => _shape[^1];

    /// <summary>Element access by multi-index. For rank 2 this is <c>Data[i*cols + j]</c>.</summary>
    public float this[params int[] indices]
    {
        get => Data[OffsetOf(indices)];
        set => Data[OffsetOf(indices)] = value;
    }

    /// <summary>Linear offset of a multi-index into <see cref="Data"/>, validating every index.</summary>
    private int OffsetOf(ReadOnlySpan<int> indices)
    {
        if (indices.Length != Rank)
        {
            throw new ShapeException($"Expected {Rank} indices for shape {Format.Shape(_shape)}, got {indices.Length}.");
        }

        var offset = 0;
        for (var i = 0; i < Rank; i++)
        {
            var index = indices[i];
            if ((uint)index >= (uint)_shape[i])
            {
                throw new ShapeException(
                    $"Index {index} is out of range for dimension {i} of size {_shape[i]} in shape {Format.Shape(_shape)}.");
            }

            offset += index * _strides[i];
        }

        return offset;
    }

    /// <summary>The number of "rows": contiguous slices along the last axis, i.e. <see cref="Length"/> / <see cref="Cols"/>.</summary>
    internal int RowCount => Length / Cols;

    /// <summary>Row-major strides for the shape: stride[i] is the product of shape[i+1..].</summary>
    internal ReadOnlySpan<int> Strides => _strides;

    // ------------------------------------------------------------------ factory methods

    /// <summary>A zero tensor. Equivalent to <c>new Tensor(shape)</c>.</summary>
    public static Tensor Zeros(params int[] shape) => new(shape);

    /// <summary>A tensor with every element equal to <paramref name="value"/>.</summary>
    public static Tensor Filled(float value, params int[] shape)
    {
        var t = new Tensor(shape);
        Array.Fill(t.Data, value);
        return t;
    }

    /// <summary>A 1-D tensor of ones.</summary>
    public static Tensor Ones(params int[] shape) => Filled(1f, shape);

    /// <summary>A tensor of random values drawn uniformly from (−scale, scale), for gradient checks and initialisation.</summary>
    public static Tensor Random(int[] shape, Random random, float scale = 1f)
    {
        var t = new Tensor(shape);
        for (var i = 0; i < t.Length; i++)
        {
            t.Data[i] = (float)(random.NextDouble() * 2.0 - 1.0) * scale;
        }

        return t;
    }

    /// <summary>A 1-D tensor from values: <c>Tensor.Of(1f, 2f, 3f)</c> has shape [3].</summary>
    public static Tensor Of(params float[] values) => new([values.Length], values);

    /// <summary>
    /// A 2-D tensor from rows: <c>Tensor.FromRows([1f, 2f], [3f, 4f])</c> has shape [2, 2].
    /// Lets you write matrices in code the way they look on paper.
    /// </summary>
    public static Tensor FromRows(params float[][] rows)
    {
        if (rows.Length == 0 || rows[0].Length == 0)
        {
            throw new ShapeException("FromRows needs at least one non-empty row.");
        }

        var cols = rows[0].Length;
        var data = new float[rows.Length * cols];
        for (var r = 0; r < rows.Length; r++)
        {
            if (rows[r].Length != cols)
            {
                throw new ShapeException($"Row {r} has {rows[r].Length} elements; expected {cols}.");
            }

            rows[r].CopyTo(data, r * cols);
        }

        return new Tensor([rows.Length, cols], data);
    }

    /// <summary>
    /// The n×n identity matrix: multiplying by it changes nothing. A useful known operand
    /// in tests of <see cref="TensorMath.MatMul"/>.
    /// </summary>
    public static Tensor Identity(int n)
    {
        var t = new Tensor(n, n);
        for (var i = 0; i < n; i++)
        {
            t[i, i] = 1f;
        }

        return t;
    }

    // ------------------------------------------------------------------ shape operations

    /// <summary>
    /// Same data, new shape. The element count must be unchanged. This reinterprets the flat
    /// array and copies nothing, so the result shares storage with this tensor.
    /// Gradients flow through unchanged: the incoming gradient is reshaped back.
    /// </summary>
    public Tensor Reshape(params int[] shape)
    {
        if (CheckedLength(shape) != Length)
        {
            throw new ShapeException($"Cannot reshape {Format.Shape(_shape)} ({Length} elements) into {Format.Shape(shape)}.");
        }

        var result = new Tensor(shape, Data);
        return Track(result, [this], static (self, a) => a.AddGrad(self.Grad!.Reshape(a.Shape.ToArray())));
    }

    /// <summary>An independent copy. Use it before mutating a tensor whose storage is shared.</summary>
    public Tensor Clone() => new(_shape, (float[])Data.Clone());

    // ------------------------------------------------------------------ elementwise operations
    //
    // Each operation computes its forward pass with a plain loop and, when any input is being
    // tracked, records how to pass an incoming gradient to its inputs. The gradient rules are
    // the derivatives from calculus, one line each: d(a+b) = da + db, d(ab) = a·db + b·da, …

    /// <summary>Elementwise sum. Shapes must match exactly.</summary>
    public Tensor Add(Tensor other)
    {
        RequireSameShape(other, "add");
        var result = new Tensor(_shape);
        for (var i = 0; i < Length; i++)
        {
            result.Data[i] = Data[i] + other.Data[i];
        }

        return Track(result, [this, other], static (self, a, b) =>
        {
            // d(a + b)/da = 1, d(a + b)/db = 1: the gradient flows to both inputs unchanged.
            a.AddGrad(self.Grad!);
            b.AddGrad(self.Grad!);
        });
    }

    /// <summary>Elementwise difference. Shapes must match exactly.</summary>
    public Tensor Sub(Tensor other)
    {
        RequireSameShape(other, "subtract");
        var result = new Tensor(_shape);
        for (var i = 0; i < Length; i++)
        {
            result.Data[i] = Data[i] - other.Data[i];
        }

        return Track(result, [this, other], static (self, a, b) =>
        {
            a.AddGrad(self.Grad!);
            b.AddGrad(self.Grad!.Neg());
        });
    }

    /// <summary>Elementwise product (Hadamard). Shapes must match exactly — this is not matrix multiplication.</summary>
    public Tensor Mul(Tensor other)
    {
        RequireSameShape(other, "multiply");
        var result = new Tensor(_shape);
        for (var i = 0; i < Length; i++)
        {
            result.Data[i] = Data[i] * other.Data[i];
        }

        return Track(result, [this, other], static (self, a, b) =>
        {
            // Product rule: d(ab)/da = b, d(ab)/db = a.
            a.AddGrad(self.Grad! * b);
            b.AddGrad(self.Grad! * a);
        });
    }

    /// <summary>Elementwise quotient. Shapes must match exactly.</summary>
    public Tensor Div(Tensor other)
    {
        RequireSameShape(other, "divide");
        var result = new Tensor(_shape);
        for (var i = 0; i < Length; i++)
        {
            result.Data[i] = Data[i] / other.Data[i];
        }

        return Track(result, [this, other], static (self, a, b) =>
        {
            // Quotient rule: d(a/b)/da = 1/b, d(a/b)/db = -a/b².
            var g = self.Grad!;
            a.AddGrad(g / b);
            if (b.RequiresGrad)
            {
                b.AddGrad((g * a) / (b * b) * -1f);
            }
        });
    }

    /// <summary>Adds a scalar to every element. The gradient is unchanged: d(x + c)/dx = 1.</summary>
    public Tensor AddScalar(float value)
    {
        var result = new Tensor(_shape);
        for (var i = 0; i < Length; i++)
        {
            result.Data[i] = Data[i] + value;
        }

        return Track(result, [this], static (self, a) => a.AddGrad(self.Grad!));
    }

    /// <summary>Multiplies every element by a scalar. The gradient is scaled by the same scalar.</summary>
    public Tensor MulScalar(float value)
    {
        var result = new Tensor(_shape);
        for (var i = 0; i < Length; i++)
        {
            result.Data[i] = Data[i] * value;
        }

        return Track(result, [this], (self, a) => a.AddGrad(self.Grad! * value));
    }

    /// <summary>Negates every element. The gradient is negated too.</summary>
    public Tensor Neg() => MulScalar(-1f);

    // ------------------------------------------------------------------ reductions

    /// <summary>Sum of all elements, as a tensor of shape [1].</summary>
    public Tensor Sum()
    {
        var sum = 0f;
        foreach (var x in Data)
        {
            sum += x;
        }

        var result = new Tensor([1], [sum]);

        // d(Σx)/dx_i = 1 for every i: every element receives the same (scalar) gradient.
        return Track(result, [this], static (self, a) => a.AddGrad(Tensor.Filled(self.Grad![0], a.Shape.ToArray())));
    }

    /// <summary>
    /// Sum along one axis (0-based). The axis disappears (<paramref name="keepDims"/> = false) or
    /// becomes size 1. Negative axes are rejected rather than guessed at.
    /// Example: a [3, 4] tensor summed over axis 1 gives shape [3] (or [3, 1] with keepDims).
    /// </summary>
    public Tensor Sum(int axis, bool keepDims = false)
    {
        axis = NormAxis(axis);
        var result = Reduce(axis, keepDims, static (a, b) => a + b, 0f);

        // The gradient of a sum is the gradient "un-summed": each input element along the reduced
        // axis receives the gradient of the output element it contributed to.
        return Track(result, [this], (self, a) => a.AddGrad(ExpandAlongAxis(self.Grad!, a.Shape.ToArray(), axis, keepDims)));
    }

    /// <summary>Mean of all elements, as a tensor of shape [1].</summary>
    public Tensor Mean() => Sum().MulScalar(1f / Length);

    /// <summary>Mean along one axis.</summary>
    public Tensor Mean(int axis, bool keepDims = false) => Sum(axis, keepDims).MulScalar(1f / _shape[NormAxis(axis)]);

    /// <summary>Largest element, as a tensor of shape [1]. Not differentiable — never used inside a training graph.</summary>
    public Tensor Max() => ReduceAll(static (a, b) => MathF.Max(a, b), float.NegativeInfinity);

    /// <summary>Maximum along one axis. Not differentiable — used for stable softmax and reporting.</summary>
    public Tensor Max(int axis, bool keepDims = false) => Reduce(NormAxis(axis), keepDims, static (a, b) => MathF.Max(a, b), float.NegativeInfinity);

    /// <summary>Smallest element, as a tensor of shape [1]. Not differentiable.</summary>
    public Tensor Min() => ReduceAll(static (a, b) => MathF.Min(a, b), float.PositiveInfinity);

    /// <summary>Reduction over every element: a single output that reads the whole flat array.</summary>
    private Tensor ReduceAll(Func<float, float, float> op, float seed)
    {
        var acc = seed;
        foreach (var x in Data)
        {
            acc = op(acc, x);
        }

        return new Tensor([1], [acc]);
    }

    /// <summary>
    /// Reduction along one validated axis. Walks every output element and gathers its inputs
    /// along the reduced axis using the strides.
    /// </summary>
    private Tensor Reduce(int axis, bool keepDims, Func<float, float, float> op, float seed)
    {
        var list = _shape.ToList();
        list.RemoveAt(axis);
        if (keepDims)
        {
            list.Insert(axis, 1);
        }

        var outShape = list.ToArray();
        if (outShape.Length == 0)
        {
            outShape = [1];
        }

        var result = new Tensor(outShape);
        var outStrides = StridesOf(outShape);
        var n = _shape[axis];
        var axisStride = _strides[axis];

        for (var flat = 0; flat < result.Length; flat++)
        {
            // Where does this output element start in the input? Decode the output index
            // and re-encode it into the input, skipping the reduced axis.
            var start = 0;
            var rest = flat;
            var inDim = 0;
            for (var d = 0; d < outShape.Length; d++)
            {
                if (!keepDims && inDim == axis)
                {
                    inDim++;
                }

                var idx = rest / outStrides[d];
                rest -= idx * outStrides[d];
                start += idx * _strides[inDim];
                inDim++;
            }

            var acc = seed;
            for (var k = 0; k < n; k++)
            {
                acc = op(acc, Data[start + k * axisStride]);
            }

            result.Data[flat] = acc;
        }

        return result;
    }

    /// <summary>
    /// Inverse of a sum along an axis: spreads a reduced gradient back over the original shape,
    /// giving every element along the reduced axis the gradient of the output it contributed to.
    /// </summary>
    internal static Tensor ExpandAlongAxis(Tensor g, int[] targetShape, int axis, bool keepDims)
    {
        var result = new Tensor(targetShape);
        var gShape = g.Shape.ToArray();
        var gStrides = StridesOf(gShape);
        var outStrides = StridesOf(targetShape);

        for (var flat = 0; flat < result.Length; flat++)
        {
            var rest = flat;
            var gOffset = 0;
            var gDim = 0;
            for (var d = 0; d < targetShape.Length; d++)
            {
                var idx = rest / outStrides[d];
                rest -= idx * outStrides[d];
                if (d == axis)
                {
                    if (keepDims)
                    {
                        gDim++;
                    }

                    continue;
                }

                gOffset += idx * gStrides[gDim];
                gDim++;
            }

            result.Data[flat] = g.Data[gOffset];
        }

        return result;
    }

    private int NormAxis(int axis) =>
        axis >= 0 && axis < Rank ? axis : throw new ShapeException($"Axis {axis} is out of range for rank {Rank}.");

    private void RequireSameShape(Tensor other, string operation)
    {
        if (!_shape.AsSpan().SequenceEqual(other._shape))
        {
            throw new ShapeException(
                $"Cannot {operation} tensors of shape {Format.Shape(_shape)} and {Format.Shape(other._shape)}.");
        }
    }

    // ------------------------------------------------------------------ helpers

    internal static int[] StridesOf(int[] shape)
    {
        var strides = new int[shape.Length];
        var stride = 1;
        for (var i = shape.Length - 1; i >= 0; i--)
        {
            strides[i] = stride;
            stride = checked(stride * shape[i]);
        }

        return strides;
    }

    private static int CheckedLength(int[] shape)
    {
        if (shape is null || shape.Length == 0)
        {
            throw new ShapeException("A tensor needs at least one dimension.");
        }

        var length = 1;
        foreach (var dim in shape)
        {
            if (dim <= 0)
            {
                throw new ShapeException($"Dimensions must be positive; got shape {Format.Shape(shape)}.");
            }

            length = checked(length * dim);
        }

        return length;
    }

    // ------------------------------------------------------------------ operators

    public static Tensor operator +(Tensor a, Tensor b) => a.Add(b);
    public static Tensor operator -(Tensor a, Tensor b) => a.Sub(b);
    public static Tensor operator *(Tensor a, Tensor b) => a.Mul(b);
    public static Tensor operator /(Tensor a, Tensor b) => a.Div(b);
    public static Tensor operator -(Tensor a) => a.Neg();
    public static Tensor operator +(Tensor a, float s) => a.AddScalar(s);
    public static Tensor operator *(Tensor a, float s) => a.MulScalar(s);
    public static Tensor operator *(float s, Tensor a) => a.MulScalar(s);
    public static Tensor operator /(Tensor a, float s) => a.MulScalar(1f / s);

    /// <summary>A short description, e.g. <c>Tensor[2, 3]</c>. Use <see cref="ToString()"/> for the values.</summary>
    public string Describe() => $"Tensor{Format.Shape(_shape)}";

    /// <summary>Pretty-printed values with shape, for debugging and experiments.</summary>
    public override string ToString() => Format.Tensor(this);
}
