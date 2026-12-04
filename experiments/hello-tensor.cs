#:project ../src/LittleLM.Core/LittleLM.Core.csproj

// Milestone 0 experiment: run it with `dotnet run experiments/hello-tensor.cs`.
//
// Everything in LittleLM is a tensor, and a tensor is just a flat array plus a shape.
// This script shows the two ideas we build on in milestone M1:
//
//   1. a row-major flat array *is* a matrix, if you know how many columns it has;
//   2. a dot product is all you need to multiply matrices.
//
// No Tensor type yet — that is exactly what M1 is for.

using LittleLM.Core;

// A 2×3 matrix stored as a flat array, row-major (last index varies fastest):
//   index(i, j) = i * columns + j
const int rows = 2, cols = 3;
float[] a = [1f, 2f, 3f,
             4f, 5f, 6f];

Console.WriteLine("A (2×3):");
PrintMatrix(a, rows, cols);

// A 3×2 matrix, the same way.
const int colsB = 2;
float[] b = [7f, 8f,
             9f, 10f,
             11f, 12f];

Console.WriteLine();
Console.WriteLine("B (3×2):");
PrintMatrix(b, cols, colsB);

// C = A·B is 2×2. Each entry is a dot product: row i of A with column j of B.
var c = new float[rows * colsB];

// Scratch buffer for one column of B, allocated once and reused (CA2014:
// a stackalloc inside a loop could overflow the stack).
Span<float> colOfB = stackalloc float[cols];

for (var i = 0; i < rows; i++)
{
    for (var j = 0; j < colsB; j++)
    {
        // Row i of A is a contiguous slice of the flat array.
        var rowOfA = a.AsSpan(i * cols, cols);

        // Column j of B is a strided walk: every colsB-th element starting at j.
        for (var k = 0; k < cols; k++)
        {
            colOfB[k] = b[k * colsB + j];
        }

        c[i * colsB + j] = VectorMath.Dot(rowOfA, colOfB);
    }
}

Console.WriteLine();
Console.WriteLine("A·B (2×2), computed as dot products:");
PrintMatrix(c, rows, colsB);

// Hand computation: C[0,0] = 1·7 + 2·9 + 3·11 = 58.  C[1,1] = 4·8 + 5·10 + 6·12 = 154.
Console.WriteLine();
Console.WriteLine($"Expected [0,0] = 58, got {c[0]}");
Console.WriteLine($"Expected [1,1] = 154, got {c[3]}");

// Sanity check the SIMD width we will use in milestone M9.
Console.WriteLine();
Console.WriteLine($"Vector<float>.Count on this machine: {System.Numerics.Vector<float>.Count} lanes");

static void PrintMatrix(ReadOnlySpan<float> m, int rows, int cols)
{
    for (var i = 0; i < rows; i++)
    {
        Console.WriteLine("  [ " + string.Join(", ", m.Slice(i * cols, cols).ToArray().Select(x => x.ToString("0"))) + " ]");
    }
}
