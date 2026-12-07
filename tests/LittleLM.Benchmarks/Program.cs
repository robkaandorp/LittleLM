using BenchmarkDotNet.Running;

namespace LittleLM.Benchmarks;

/// <summary>
/// M9's benchmark entry point.
///
/// Examples:
///   dotnet run -c Release --project tests/LittleLM.Benchmarks -- --filter *Vector*
///   dotnet run -c Release --project tests/LittleLM.Benchmarks -- --filter *TrainingStep*
///   dotnet run -c Release --project tests/LittleLM.Benchmarks -- --list flat
///
/// BenchmarkDotNet is the only benchmark-only dependency in the repository (design §5, M9);
/// it is never referenced by LittleLM.Core or the CLI.
/// </summary>
public static class Program
{
    public static void Main(string[] args)
    {
        BenchmarkSwitcher.FromAssembly(typeof(Program).Assembly).Run(args);
    }
}