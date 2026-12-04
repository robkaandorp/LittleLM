using LittleLM.Core;

namespace LittleLM.Cli;

/// <summary>
/// Command-line front end. Milestone 0 wires up argument handling only;
/// the real commands arrive with their milestones (train: M7, sample: M8).
/// </summary>
public static class Program
{
    public static int Main(string[] args)
    {
        if (args.Length == 0 || args[0] is "--help" or "-h" or "help")
        {
            PrintHelp();
            return 0;
        }

        if (args[0] is "--version" or "-v")
        {
            Console.WriteLine($"LittleLM {typeof(VectorMath).Assembly.GetName().Version} on {Environment.Version}");
            return 0;
        }

        var command = args[0].ToLowerInvariant();
        var milestones = new Dictionary<string, string>
        {
            ["train"] = "M7 — Training a GPT",
            ["sample"] = "M8 — Generation",
            ["inspect"] = "M6 — Transformer block and model",
        };

        if (milestones.TryGetValue(command, out var milestone))
        {
            Console.Error.WriteLine($"'{command}' is not implemented yet. It arrives with milestone {milestone}.");
            Console.Error.WriteLine("See docs/DESIGN.md for the roadmap.");
            return 2;
        }

        Console.Error.WriteLine($"Unknown command '{args[0]}'.");
        PrintHelp();
        return 1;
    }

    private static void PrintHelp()
    {
        Console.WriteLine("LittleLM — a little LLM built from scratch in C# (.NET 11)");
        Console.WriteLine();
        Console.WriteLine("Usage: littlelm <command> [options]");
        Console.WriteLine();
        Console.WriteLine("Commands:");
        Console.WriteLine("  train       Train the model on a corpus            (milestone M7)");
        Console.WriteLine("  sample      Generate text from a trained model    (milestone M8)");
        Console.WriteLine("  inspect     Print model structure and parameters   (milestone M6)");
        Console.WriteLine();
        Console.WriteLine("Options:");
        Console.WriteLine("  --version   Print version information");
        Console.WriteLine("  --help      Show this help");
    }
}
