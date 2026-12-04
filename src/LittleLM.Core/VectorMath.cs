namespace LittleLM.Core;

/// <summary>
/// Small vector primitives shared by the tensor code. Milestone M0 ships the plain
/// scalar loop; M9 adds a SIMD path and measures the difference.
/// </summary>
public static class VectorMath
{
    /// <summary>
    /// Dot product of two equal-length spans: Σ a[i]·b[i]. Scalar loop, no SIMD.
    /// </summary>
    public static float Dot(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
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
}
