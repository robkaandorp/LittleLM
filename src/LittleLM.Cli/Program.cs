using LittleLM.Core;

namespace LittleLM.Cli;

/// <summary>
/// Command-line front end. <c>inspect</c> builds a model from a configuration and prints its structure
/// and parameter count (M6). <c>train</c> and <c>sample</c> arrive with M7 and M8.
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
        };

        if (milestones.TryGetValue(command, out var milestone))
        {
            Console.Error.WriteLine($"'{command}' is not implemented yet. It arrives with milestone {milestone}.");
            Console.Error.WriteLine("See docs/DESIGN.md for the roadmap.");
            return 2;
        }

        if (command == "inspect")
        {
            return Inspect(args[1..]);
        }

        Console.Error.WriteLine($"Unknown command '{args[0]}'.");
        PrintHelp();
        return 1;
    }

    /// <summary>
    /// Builds a model (without training it) and prints what it is made of. The default is the reference
    /// configuration of design §3.2; every dimension can be overridden to see how the count scales.
    /// </summary>
    private static int Inspect(string[] args)
    {
        var vocab = 65;
        var context = 128;
        var dModel = 128;
        var layers = 4;
        var heads = 4;
        int? feedForward = null;
        try
        {
            for (var i = 0; i < args.Length; i++)
            {
                var option = args[i].ToLowerInvariant();
                int Value()
                {
                    if (i + 1 >= args.Length || !int.TryParse(args[i + 1], out var parsed))
                    {
                        throw new ArgumentException($"{option} needs an integer.");
                    }

                    return parsed;
                }

                switch (option)
                {
                    case "--vocab": vocab = Value(); i++; break;
                    case "--context": context = Value(); i++; break;
                    case "--d-model": dModel = Value(); i++; break;
                    case "--layers": layers = Value(); i++; break;
                    case "--heads": heads = Value(); i++; break;
                    case "--d-ff": feedForward = Value(); i++; break;
                    default:
                        Console.Error.WriteLine($"Unknown option '{args[i]}'.");
                        Console.Error.WriteLine("Options: --vocab N --context N --d-model N --layers N --heads N --d-ff N");
                        return 1;
                }
            }

            var config = new GptConfig(vocab, context, dModel, layers, heads, feedForward);
            var model = new Gpt(config, new Random(0));
            Console.Write(model.Describe());
            return 0;
        }
        catch (ArgumentException ex)
        {
            Console.Error.WriteLine(ex.Message);
            return 1;
        }
    }

    private static void PrintHelp()
    {
        Console.WriteLine("LittleLM — a little LLM built from scratch in C# (.NET 11)");
        Console.WriteLine();
        Console.WriteLine("Usage: littlelm <command> [options]");
        Console.WriteLine();
        Console.WriteLine("Commands:");
        Console.WriteLine("  inspect     Print a model's structure and parameter count  (milestone M6)");
        Console.WriteLine("  train       Train the model on a corpus                   (milestone M7)");
        Console.WriteLine("  sample      Generate text from a trained model            (milestone M8)");
        Console.WriteLine();
        Console.WriteLine("inspect options (defaults are the reference configuration of docs/DESIGN.md §3.2):");
        Console.WriteLine("  --vocab N        vocabulary size            (65)");
        Console.WriteLine("  --context N      maximum context length     (128)");
        Console.WriteLine("  --d-model N      embedding width           (128)");
        Console.WriteLine("  --layers N       Transformer blocks        (4)");
        Console.WriteLine("  --heads N        attention heads per block  (4)");
        Console.WriteLine("  --d-ff N         MLP hidden width          (4 × d-model)");
        Console.WriteLine();
        Console.WriteLine("Options:");
        Console.WriteLine("  --version   Print version information");
        Console.WriteLine("  --help      Show this help");
    }
}
