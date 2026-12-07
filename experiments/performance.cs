#:project ../src/LittleLM.Core/LittleLM.Core.csproj

// Milestone 9 experiment: `dotnet run -c Release experiments/performance.cs`
//
// The three ways M9 makes the same model cheaper, measured on this machine:
//   1. a scalar dot product against a Vector<float> dot product;
//   2. the M7 i-k-j matmul against the same loop with a SIMD inner update;
//   3. one whole-batch training step against independent batch slices on all cores.
//
// Numbers are measurements, not assertions. The reference configuration is design §3.2's
// 826,433-parameter model; the small one is the default of `train`. Both use batch 16.

using System.Diagnostics;
using LittleLM.Core;

Console.WriteLine($"Vector<float>.Count = {VectorMath.Width} float lanes (hardware accelerated: {System.Numerics.Vector.IsHardwareAccelerated})");
Console.WriteLine();

// ---- 1. Dot product: scalar against SIMD ---------------------------------------

Console.WriteLine("1. Dot product (best of repeated runs)");
Console.WriteLine($"{"length",10} {"scalar ms",12} {"SIMD ms",12} {"speedup",10}");
var rng = new Random(1);
foreach (var n in new[] { 32, 64, 128, 512, 1024 })
{
    var a = new float[n];
    var b = new float[n];
    for (var i = 0; i < n; i++)
    {
        a[i] = (float)rng.NextDouble();
        b[i] = (float)rng.NextDouble();
    }

    var reps = Math.Max(1000, 10_000_000 / n);
    _ = VectorMath.ScalarDot(a, b);
    var sw = Stopwatch.StartNew();
    for (var r = 0; r < reps; r++) _ = VectorMath.ScalarDot(a, b);
    sw.Stop();
    var scalarMs = sw.Elapsed.TotalMilliseconds;

    _ = VectorMath.Dot(a, b);
    sw.Restart();
    for (var r = 0; r < reps; r++) _ = VectorMath.Dot(a, b);
    sw.Stop();
    var simdMs = sw.Elapsed.TotalMilliseconds;

    Console.WriteLine($"{n,10} {scalarMs / reps,12:F4} {simdMs / reps,12:F4} {scalarMs / simdMs,9:F1}x");
}

Console.WriteLine();

// ---- 2. MatMul: the M7 kernel against the M9 kernel ----------------------------

Console.WriteLine("2. MatMul, one thread (the M7 loop, then the same loop with a SIMD inner update)");
Console.WriteLine($"{"shape",24} {"M7 ms",10} {"M9 ms",10} {"speedup",10}");
var serial = new MatMulOptions(UseSimd: true, MaxDegreeOfParallelism: 1);
foreach (var (m, k, n) in new[] { (128, 128, 128), (512, 128, 128), (512, 128, 512), (2048, 128, 128), (2048, 512, 128) })
{
    var a = Tensor.Random([m, k], rng, 0.1f);
    var b = Tensor.Random([k, n], rng, 0.1f);
    var reps = Math.Max(3, 200 / (m / 128));
    var bestNaive = double.MaxValue;
    var bestSimd = double.MaxValue;
    for (var r = 0; r < reps; r++)
    {
        var sw = Stopwatch.StartNew();
        _ = TensorMath.MatMulNaive(a, b);
        sw.Stop();
        bestNaive = Math.Min(bestNaive, sw.Elapsed.TotalMilliseconds);

        sw.Restart();
        _ = TensorMath.MatMul(a, b, serial);
        sw.Stop();
        bestSimd = Math.Min(bestSimd, sw.Elapsed.TotalMilliseconds);
    }

    Console.WriteLine($"{$"[{m},{k}]·[{k},{n}]",24} {bestNaive,10:F2} {bestSimd,10:F2} {bestNaive / bestSimd,9:F1}x");
}

Console.WriteLine();

// ---- 3. Training step: full batch against batch slices -------------------------

Console.WriteLine("3. Full training step (forward + backward + AdamW), batch 16");
Console.WriteLine($"{"model / kernel",38} {"ms/step",10} {"tok/s",10} {"MiB/step",10}");
Measure("M7: reference, scalar, one graph", GptConfig.Reference(65), naive: true, slice: int.MaxValue);
Measure("M9: reference, SIMD, batch slices", GptConfig.Reference(65), naive: false, slice: 0);
Measure("M9: reference, SIMD, one row each", GptConfig.Reference(65), naive: false, slice: 1);
Measure("M7: small, scalar, one graph", GptConfig.Small(65), naive: true, slice: int.MaxValue);
Measure("M9: small, SIMD, batch slices", GptConfig.Small(65), naive: false, slice: 0);

void Measure(string name, GptConfig config, bool naive, int slice)
{
    // MatMulNaive is used for the M7 column only if we can route all matmuls through it. The
    // training graph itself is what matters here, so the M7 number is reconstructed by running
    // the M9 code with SIMD off and one serial graph: same model, same data, same steps.
    TensorMath.ExecutionOptions = new MatMulOptions(UseSimd: !naive, MaxDegreeOfParallelism: 1);
    var context = config.ContextLength;
    var ids = new int[16 * context];
    var targets = new int[16 * context];
    for (var i = 0; i < ids.Length; i++)
    {
        ids[i] = (i * 7 + 3) % config.VocabSize;
        targets[i] = (i * 7 + 10) % config.VocabSize;
    }

    var batch = new Batch(ids, targets, 16, context);
    var model = new Gpt(config, new Random(4));
    var trainer = new Trainer(model, new AdamW(model.Parameters(), 3e-3f)) { ParallelBatchSize = slice };
    for (var i = 0; i < 2; i++)
    {
        trainer.Step(batch, i);
    }

    GC.Collect();
    GC.WaitForPendingFinalizers();
    GC.Collect();
    var allocatedBefore = GC.GetTotalAllocatedBytes(precise: true);
    var sw = Stopwatch.StartNew();
    var loss = 0f;
    const int reps = 3;
    for (var i = 0; i < reps; i++)
    {
        loss = trainer.Step(batch, 2 + i);
    }

    sw.Stop();
    var allocatedAfter = GC.GetTotalAllocatedBytes(precise: true);
    var ms = sw.Elapsed.TotalMilliseconds / reps;
    Console.WriteLine($"{name,38} {ms,10:F1} {16 * context * 1000 / ms,10:F0} {(allocatedAfter - allocatedBefore) / 1048576d / reps,10:F1}   loss {loss:F3}");
}
