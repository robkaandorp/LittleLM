using System.Numerics;
using System.Runtime.InteropServices;

namespace LittleLM.Core;

/// <summary>
/// Small vector primitives shared by the tensor code. Each operation has an explicit
/// <see cref="Vector{T}"/> path (SIMD) and a scalar tail for the remaining elements.
/// </summary>
/// <remarks>
/// <para>
/// <see cref="Vector{T}"/> is the base class library's portable SIMD type: on this machine a
/// <c>Vector&lt;float&gt;</c> holds 8 floats (AVX2), so one instruction replaces eight scalar
/// operations. The dot product keeps several accumulators, which breaks the dependency
/// chain between additions — a single accumulator would have to wait for each addition
/// before starting the next one.
/// </para>
/// <para>
/// <b>The result is not bit-for-bit the scalar result.</b> SIMD changes the order of the
/// additions, and float32 addition is not associative: <c>(a + b) + c</c> can differ by a few
/// last-bit units from <c>a + (b + c)</c>. The scalar loops are kept as <c>ScalarDot</c> and
/// <c>ScalarAddScaled</c> so tests and benchmarks can compare the two paths; agreement is
/// therefore specified as a tolerance, not as equality.
/// </para>
/// </remarks>
public static class VectorMath
{
    /// <summary>Number of floats one SIMD lane group holds on this machine (8 with AVX2, 4 with SSE2).</summary>
    public static int Width => Vector<float>.Count;

    /// <summary>Dot product of two equal-length spans: Σ a[i]·b[i], using SIMD where possible.</summary>
    public static float Dot(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        if (a.Length != b.Length)
        {
            throw new ArgumentException($"Length mismatch: {a.Length} vs {b.Length}.");
        }

        if (!Vector.IsHardwareAccelerated || a.Length < Vector<float>.Count)
        {
            return ScalarDot(a, b);
        }

        var width = Vector<float>.Count;
        var i = 0;
        var acc0 = Vector<float>.Zero;
        var acc1 = Vector<float>.Zero;
        var acc2 = Vector<float>.Zero;
        var acc3 = Vector<float>.Zero;

        // Four accumulators and 4× unrolling: independent adds can execute in parallel instead
        // of waiting on one long serial dependency chain.
        for (; i <= a.Length - 4 * width; i += 4 * width)
        {
            acc0 += new Vector<float>(a.Slice(i, width)) * new Vector<float>(b.Slice(i, width));
            acc1 += new Vector<float>(a.Slice(i + width, width)) * new Vector<float>(b.Slice(i + width, width));
            acc2 += new Vector<float>(a.Slice(i + 2 * width, width)) * new Vector<float>(b.Slice(i + 2 * width, width));
            acc3 += new Vector<float>(a.Slice(i + 3 * width, width)) * new Vector<float>(b.Slice(i + 3 * width, width));
        }

        var sum = Vector.Sum((acc0 + acc1) + (acc2 + acc3));
        for (; i <= a.Length - width; i += width)
        {
            sum += Vector.Sum(new Vector<float>(a.Slice(i, width)) * new Vector<float>(b.Slice(i, width)));
        }

        for (; i < a.Length; i++)
        {
            sum += a[i] * b[i];
        }

        return sum;
    }

    /// <summary>The original scalar dot product, kept as the reference for tests and benchmarks.</summary>
    public static float ScalarDot(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        if (a.Length != b.Length)
        {
            throw new ArgumentException($"Length mismatch: {a.Length} vs {b.Length}.");
        }

        var sum = 0f;
        for (var i = 0; i < a.Length; i++)
        {
            sum += a[i] * b[i];
        }

        return sum;
    }

    /// <summary>
    /// <c>destination[i] += factor · source[i]</c> — the inner operation of the i-k-j matrix
    /// multiplication, vectorised over the contiguous destination and source rows.
    /// </summary>
    public static void AddScaled(Span<float> destination, ReadOnlySpan<float> source, float factor)
    {
        if (destination.Length != source.Length)
        {
            throw new ArgumentException($"Length mismatch: {destination.Length} vs {source.Length}.");
        }

        if (!Vector.IsHardwareAccelerated || destination.Length < Vector<float>.Count)
        {
            ScalarAddScaled(destination, source, factor);
            return;
        }

        var width = Vector<float>.Count;
        var factorVector = new Vector<float>(factor);
        var i = 0;
        for (; i <= destination.Length - 4 * width; i += 4 * width)
        {
            var d0 = new Vector<float>(destination.Slice(i, width));
            var d1 = new Vector<float>(destination.Slice(i + width, width));
            var d2 = new Vector<float>(destination.Slice(i + 2 * width, width));
            var d3 = new Vector<float>(destination.Slice(i + 3 * width, width));
            (d0 + factorVector * new Vector<float>(source.Slice(i, width))).CopyTo(destination.Slice(i, width));
            (d1 + factorVector * new Vector<float>(source.Slice(i + width, width))).CopyTo(destination.Slice(i + width, width));
            (d2 + factorVector * new Vector<float>(source.Slice(i + 2 * width, width))).CopyTo(destination.Slice(i + 2 * width, width));
            (d3 + factorVector * new Vector<float>(source.Slice(i + 3 * width, width))).CopyTo(destination.Slice(i + 3 * width, width));
        }

        for (; i <= destination.Length - width; i += width)
        {
            var d = new Vector<float>(destination.Slice(i, width));
            (d + factorVector * new Vector<float>(source.Slice(i, width))).CopyTo(destination.Slice(i, width));
        }

        for (; i < destination.Length; i++)
        {
            destination[i] += factor * source[i];
        }
    }

    /// <summary>The original scalar inner loop, kept as the reference for tests and benchmarks.</summary>
    public static void ScalarAddScaled(Span<float> destination, ReadOnlySpan<float> source, float factor)
    {
        if (destination.Length != source.Length)
        {
            throw new ArgumentException($"Length mismatch: {destination.Length} vs {source.Length}.");
        }

        for (var i = 0; i < destination.Length; i++)
        {
            destination[i] += factor * source[i];
        }
    }

    /// <summary>
    /// Copies <paramref name="length"/> floats between raw arrays with no per-element bounds checks.
    /// Used by the direct head-split/merge path, where the ranges were validated by the shapes.
    /// </summary>
    internal static void Copy(float[] source, int sourceOffset, float[] destination, int destinationOffset, int length) =>
        MemoryMarshal.CreateSpan(ref source[sourceOffset], length).CopyTo(MemoryMarshal.CreateSpan(ref destination[destinationOffset], length));
}
