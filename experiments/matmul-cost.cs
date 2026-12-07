#:project ../src/LittleLM.Core/LittleLM.Core.csproj

// Milestone 1 experiment: `dotnet run experiments/matmul-cost.cs`
//
// Two things:
//   1. the Tensor type in action — shapes, elementwise math, reductions, softmax;
//   2. how the cost of a naive matrix multiplication grows with the size of the matrix.
//      Doubling n means 8× the work (n³: each of n² outputs is a dot product of length n).
//      Milestone M9 keeps this loop as TensorMath.MatMulNaive so the speedup can be measured
//      against it directly. It is no longer the default MatMul kernel.

using System.Diagnostics;
using LittleLM.Core;

// ---- 1. Tensors in action -------------------------------------------------------

var a = Tensor.FromRows([1f, 2f, 3f], [4f, 5f, 6f]);
var b = Tensor.FromRows([7f, 8f], [9f, 10f], [11f, 12f]);

Console.WriteLine($"A = {a}          ({a.Describe()})");
Console.WriteLine($"B = {b}      ({b.Describe()})");
Console.WriteLine($"A·B = {TensorMath.MatMul(a, b)}        (each entry is a dot product of a row of A and a column of B)");
Console.WriteLine($"Aᵀ = {TensorMath.Transpose(a)}");
Console.WriteLine();

// A bias is added to every row — the "+ b" in y = x·W + b.
// (Both logit rows happen to differ only by a constant, so their softmax rows come out identical:
//  softmax(x + c) == softmax(x). That is the stability trick from SoftmaxTests, seen in the wild.)
var logits = TensorMath.MatMul(a, Tensor.FromRows([1f, 0f, 1f], [0f, 1f, 0f], [1f, 1f, 1f]));
Console.WriteLine($"logits  = {logits}");
Console.WriteLine($"softmax = {TensorMath.Softmax(logits)}   (every row now sums to 1)");
Console.WriteLine($"row sums = {TensorMath.MatMul(TensorMath.Softmax(logits), Tensor.Filled(1f, 3))}");
Console.WriteLine();

// Reductions are how losses and normalisation statistics are computed later.
Console.WriteLine($"sum of all = {a.Sum()}, sum per row = {a.Sum(1)}, max per column = {a.Max(0)}");
Console.WriteLine();

// ---- 2. The cost of a naive matmul ----------------------------------------------

Console.WriteLine("Naive MatMul, i-k-j loop order, single thread (float32):");
Console.WriteLine();
Console.WriteLine($"{"n",5} {"n³",15} {"ms",10} {"MFLOP/s",10}   (1 matmul = 2·n³ floating-point operations)");
Console.WriteLine();

const int repetitions = 3;
foreach (var n in new[] { 64, 128, 256, 512, 1024 })
{
    var x = Tensor.Filled(0.01f, n, n);
    var w = Tensor.Filled(0.02f, n, n);

    // Warm up once so JIT costs are not counted, then take the best of a few runs.
    _ = TensorMath.MatMulNaive(x, w);

    var best = double.MaxValue;
    for (var r = 0; r < repetitions; r++)
    {
        var sw = Stopwatch.StartNew();
        _ = TensorMath.MatMulNaive(x, w);
        sw.Stop();
        best = Math.Min(best, sw.Elapsed.TotalMilliseconds);
    }

    var flops = 2.0 * n * n * n;
    Console.WriteLine($"{n,5} {n * n * n,15:N0} {best,10:N2} {flops / (best / 1000) / 1e6,10:N0}");
}

Console.WriteLine();
Console.WriteLine("Each step of n → 2n multiplies the time by roughly 8: the cubic wall that M9 has to push against.");
Console.WriteLine($"(On this machine Vector<float>.Count = {System.Numerics.Vector<float>.Count}; this table deliberately uses the scalar M7 kernel.)");
Console.WriteLine("Run experiments/performance.cs to compare it with the SIMD default.");
