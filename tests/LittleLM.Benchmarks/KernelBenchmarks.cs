using BenchmarkDotNet.Attributes;
using BenchmarkDotNet.Columns;
using BenchmarkDotNet.Configs;
using BenchmarkDotNet.Diagnosers;
using BenchmarkDotNet.Jobs;
using BenchmarkDotNet.Order;
using LittleLM.Core;

namespace LittleLM.Benchmarks;

/// <summary>
/// M9's before/after suite. Kernels run in a few minutes in a Release build. The training-step
/// benchmarks intentionally use real models: the reference cases each build an 826k-parameter
/// model, so their memory footprint is higher (about 5 GB per run of the full suite, measured).
/// <see cref="ShortRunConfig"/> is used for iteration and <see cref="RecordedRunConfig"/>
/// for the numbers documented in docs/DESIGN.md.
/// </summary>
public abstract class BenchmarkConfig : ManualConfig
{
    protected BenchmarkConfig()
    {
        // No explicit runtime: BenchmarkDotNet detects the net11.0 target of this project and
        // prints the actual runtime in the summary. 0.16 preview 2 is used because 0.15.8's
        // runtime detection cannot recognise .NET 11. Execution is sequential: training benchmarks
        // set TensorMath.ExecutionOptions to select the kernel being measured.
        AddDiagnoser(MemoryDiagnoser.Default);
        AddColumn(StatisticColumn.P50, StatisticColumn.P95, StatisticColumn.OperationsPerSecond);
        WithOrderer(new DefaultOrderer(SummaryOrderPolicy.Declared));
    }
}

/// <summary>
/// The run used for the numbers in DESIGN.md. With no job baked in, BenchmarkDotNet's normal
/// default applies; passing <c>--job short</c> (or <c>--job dry</c>) selects just that job.
/// </summary>
public sealed class RecordedRunConfig : BenchmarkConfig;

/// <summary>A short run for iteration; useful when switching a benchmark's Config attribute.</summary>
public sealed class ShortRunConfig : BenchmarkConfig
{
    public ShortRunConfig() => AddJob(Job.ShortRun);
}

/// <summary>
/// The two primitive kernels that account for most scalar work: a dot product and the
/// <c>destination += factor · source</c> update inside the i-k-j matmul.
/// </summary>
[Config(typeof(RecordedRunConfig))]
public class VectorKernelBenchmarks
{
    private float[] _a = [];
    private float[] _b = [];
    private float[] _destination = [];

    [Params(64, 128, 512)]
    public int Length { get; set; }

    [GlobalSetup]
    public void Setup()
    {
        var rng = new Random(1);
        _a = new float[Length];
        _b = new float[Length];
        _destination = new float[Length];
        for (var i = 0; i < Length; i++)
        {
            _a[i] = (float)rng.NextDouble();
            _b[i] = (float)rng.NextDouble();
            _destination[i] = 0.5f;
        }
    }

    [Benchmark(Baseline = true, Description = "scalar dot")]
    public float ScalarDot() => VectorMath.ScalarDot(_a, _b);

    [Benchmark(Description = "Vector<float> dot")]
    public float SimdDot() => VectorMath.Dot(_a, _b);

    [Benchmark(Description = "scalar destination += factor * source")]
    public void ScalarAddScaled() => VectorMath.ScalarAddScaled(_destination, _b, 0.25f);

    [Benchmark(Description = "Vector<float> destination += factor * source")]
    public void SimdAddScaled() => VectorMath.AddScaled(_destination, _b, 0.25f);
}

/// <summary>
/// Matrix multiplication in the shapes the model actually uses: the MLP expansion, a projection
/// over the batch, and an attention-score product. M7 is the scalar i-k-j loop; M9 is the same
/// loop with the vectorised inner update.
/// </summary>
[Config(typeof(RecordedRunConfig))]
public class MatMulBenchmarks
{
    private Tensor _a = null!;
    private Tensor _b = null!;

    [Params(128, 512, 2048)]
    public int Rows { get; set; }

    [Params(128, 512)]
    public int Inner { get; set; }

    [Params(128)]
    public int Cols { get; set; }

    [GlobalSetup]
    public void Setup()
    {
        var rng = new Random(2);
        _a = Tensor.Random([Rows, Inner], rng, 0.1f);
        _b = Tensor.Random([Inner, Cols], rng, 0.1f);
    }

    [Benchmark(Baseline = true, Description = "M7 scalar i-k-j")]
    public Tensor Naive() => TensorMath.MatMulNaive(_a, _b);

    [Benchmark(Description = "M9 SIMD i-k-j (one thread)")]
    public Tensor Simd() => TensorMath.MatMul(_a, _b, new MatMulOptions(UseSimd: true, MaxDegreeOfParallelism: 1));
}

/// <summary>
/// One full AdamW training step on a model. <see cref="NaiveSerial"/> is the M7 execution model
/// (scalar kernels, one graph); <see cref="SimdSerial"/> adds only SIMD; <see cref="ParallelSlices"/>
/// adds M9's batch-slice parallelism. The model and batch are identical across all three.
/// </summary>
[Config(typeof(RecordedRunConfig))]
public class TrainingStepBenchmarks
{
    private GptConfig _config = null!;
    private Batch _batch;
    private Gpt _model = null!;
    private Trainer _trainer = null!;

    [Params("Small", "Reference")]
    public string Model { get; set; } = "Small";

    [GlobalSetup]
    public void Setup()
    {
        _config = Model == "Reference" ? GptConfig.Reference(65) : GptConfig.Small(65);
        var context = _config.ContextLength;
        var inputs = new int[16 * context];
        var targets = new int[16 * context];
        for (var i = 0; i < inputs.Length; i++)
        {
            inputs[i] = (i * 7 + 3) % _config.VocabSize;
            targets[i] = (i * 7 + 10) % _config.VocabSize;
        }

        _batch = new Batch(inputs, targets, 16, context);
    }

    [IterationSetup]
    public void StartIteration()
    {
        // Fresh model per iteration so AdamW's moments cannot accumulate across benchmark
        // iterations and every measured step sees identical parameters. Construction is outside
        // the measured operation.
        _model = new Gpt(_config, new Random(4));
        _trainer = new Trainer(_model, new AdamW(_model.Parameters(), 3e-3f));
    }

    [Benchmark(Baseline = true, Description = "M7: scalar kernels, one graph")]
    public float NaiveSerial() => Run(useSimd: false, slice: int.MaxValue);

    [Benchmark(Description = "SIMD kernels, one graph")]
    public float SimdSerial() => Run(useSimd: true, slice: int.MaxValue);

    [Benchmark(Description = "M9: SIMD kernels, batch slices")]
    public float ParallelSlices() => Run(useSimd: true, slice: 0);

    private float Run(bool useSimd, int slice)
    {
        TensorMath.ExecutionOptions = new MatMulOptions(UseSimd: useSimd, MaxDegreeOfParallelism: 1);
        _trainer.ParallelBatchSize = slice;
        // One warm-up step also primes the JIT and the optimiser's moment arrays. It is part of
        // every benchmark equally, so the comparison stays fair.
        _ = _trainer.Step(_batch, 0);
        return _trainer.Step(_batch, 1);
    }
}