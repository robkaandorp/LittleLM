using LittleLM.Core;

namespace LittleLM.Tests;

/// <summary>
/// Milestone 0 smoke tests: the toolchain is what the design assumes.
/// These fail loudly if the SDK, runtime or SIMD width ever changes under us.
/// </summary>
public sealed class EnvironmentTests
{
    [Fact]
    public void RuntimeIsNet11OrLater()
    {
        var version = Environment.Version;
        Assert.True(version.Major >= 11, $"Expected .NET 11+, found {version}");
    }

    [Fact]
    public void ProcessIs64Bit()
    {
        Assert.Equal(8, IntPtr.Size);
    }

    [Fact]
    public void VectorFloatHasAtLeastFourLanes()
    {
        // 4 lanes = SSE (128-bit). 8 = AVX2 (256-bit), which is what we expect on
        // modern x64 hardware. The fast kernels in milestone M9 rely on this.
        var lanes = System.Numerics.Vector<float>.Count;
        Assert.True(lanes >= 4, $"Vector<float>.Count is {lanes}");
    }
}

public sealed class VectorMathTests
{
    [Fact]
    public void DotProductMatchesHandComputation()
    {
        // 1·4 + 2·5 + 3·6 = 4 + 10 + 18 = 32
        float[] a = [1f, 2f, 3f];
        float[] b = [4f, 5f, 6f];

        Assert.Equal(32f, VectorMath.Dot(a, b));
    }

    [Fact]
    public void DotProductOfEmptySpansIsZero()
    {
        Assert.Equal(0f, VectorMath.Dot(ReadOnlySpan<float>.Empty, ReadOnlySpan<float>.Empty));
    }

    [Fact]
    public void DotProductRejectsMismatchedLengths()
    {
        Assert.Throws<ArgumentException>(() => VectorMath.Dot([1f], [1f, 2f]));
    }
}
