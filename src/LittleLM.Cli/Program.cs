using LittleLM.Core;

namespace LittleLM.Cli;

/// <summary>
/// Command-line front end: <c>inspect</c> (M6), <c>train</c> (M7) and <c>sample</c> (M8).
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
        switch (command)
        {
            case "inspect":
                return Inspect(args[1..]);
            case "train":
                return Train(args[1..]);
            case "sample":
                return Sample(args[1..]);
        }

        Console.Error.WriteLine($"Unknown command '{args[0]}'.");
        PrintHelp();
        return 1;
    }

    /// <summary>Maps <c>--name value</c> pairs onto a dictionary; <paramref name="numeric"/> names must parse.</summary>
    private static Dictionary<string, string> Options(string[] args, string[] allowed)
    {
        var options = new Dictionary<string, string>();
        for (var i = 0; i < args.Length; i++)
        {
            var name = args[i].ToLowerInvariant();
            if (!allowed.Contains(name))
            {
                throw new ArgumentException($"Unknown option '{args[i]}'.");
            }

            if (i + 1 >= args.Length)
            {
                throw new ArgumentException($"{name} needs a value.");
            }

            options[name] = args[++i];
        }

        return options;
    }

    private static int Get(Dictionary<string, string> o, string name, int fallback) => o.TryGetValue(name, out var v) ? int.Parse(v, System.Globalization.CultureInfo.InvariantCulture) : fallback;

    private static float Get(Dictionary<string, string> o, string name, float fallback) => o.TryGetValue(name, out var v) ? float.Parse(v, System.Globalization.CultureInfo.InvariantCulture) : fallback;

    /// <summary>
    /// Builds a model (without training it) and prints what it is made of. The default is the reference
    /// configuration of design §3.2; every dimension can be overridden to see how the count scales.
    /// </summary>
    private static int Inspect(string[] args)
    {
        try
        {
            var o = Options(args, ["--vocab", "--context", "--d-model", "--layers", "--heads", "--d-ff"]);
            var dff = Get(o, "--d-ff", -1);
            var model = new Gpt(new GptConfig(Get(o, "--vocab", 65), Get(o, "--context", 128), Get(o, "--d-model", 128), Get(o, "--layers", 4), Get(o, "--heads", 4), dff >= 0 ? dff : null), new Random(0));
            Console.Write(model.Describe());
            return 0;
        }
        catch (Exception ex) when (ex is ArgumentException or FormatException or OverflowException)
        {
            return Fail(ex.Message);
        }
    }

    /// <summary>
    /// Trains a model on a text corpus with next-token cross-entropy and saves the result. Prints the
    /// unigram and bigram baselines first, then one line of the loss curve per log interval.
    /// </summary>
    private static int Train(string[] args)
    {
        try
        {
            var o = Options(args,
                ["--data", "--steps", "--batch", "--context", "--d-model", "--layers", "--heads", "--d-ff", "--lr", "--warmup", "--weight-decay",
                 "--seed", "--log-every", "--val-every", "--out", "--reference"]);
            var data = o.GetValueOrDefault("--data", "data/tiny-shakespeare.txt");
            if (!File.Exists(data))
            {
                return Fail($"'{data}' not found. Tiny Shakespeare: curl -o data/tiny-shakespeare.txt https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt");
            }

            var text = File.ReadAllText(data);
            var tokenizer = Tokenizer.FromText(text);
            var config = o.ContainsKey("--reference")
                ? GptConfig.Reference(tokenizer.VocabSize)
                : GptConfig.Small(tokenizer.VocabSize);
            var feedForward = Get(o, "--d-ff", config.DFeedForward ?? -1);
            var modelConfig = new GptConfig(
                tokenizer.VocabSize,
                Get(o, "--context", config.ContextLength),
                Get(o, "--d-model", config.DModel),
                Get(o, "--layers", config.NLayers),
                Get(o, "--heads", config.NHeads),
                feedForward >= 0 ? feedForward : null);
            var steps = Get(o, "--steps", 1000);
            var batch = Get(o, "--batch", 16);
            var lr = Get(o, "--lr", 3e-3f);
            var warmup = Get(o, "--warmup", 100);
            var seed = Get(o, "--seed", 1);
            var logEvery = Get(o, "--log-every", 50);
            var valEvery = Get(o, "--val-every", 200);
            var output = o.GetValueOrDefault("--out", "littlelm.lm");

            Console.WriteLine($"LittleLM — training on {data} ({text.Length:N0} characters, {tokenizer.VocabSize} symbols)");
            Console.WriteLine(modelConfig);
            var model = new Gpt(modelConfig, new Random(seed));
            Console.WriteLine($"{model.ParameterCount():N0} parameters, {steps} steps of {batch} × {modelConfig.ContextLength} tokens, lr {lr} with {warmup} warmup steps and cosine decay");
            Console.WriteLine();

            var ids = tokenizer.Encode(text);
            var loader = new DataLoader(ids, modelConfig.ContextLength, batch, new Random(seed));
            var train = ids.AsSpan(0, loader.TrainEnd).ToArray();
            var validation = ids.AsSpan(loader.TrainEnd).ToArray();
            var unigram = Baselines.UnigramLoss(train, validation, tokenizer.VocabSize);
            var bigram = Baselines.BigramLoss(train, validation, tokenizer.VocabSize);
            Console.WriteLine($"Baselines on the held-out {loader.ValidationTokens:N0} tokens: unigram {unigram:F3}, bigram {bigram:F3} (a model must get below these to know anything about sequences)");
            Console.WriteLine();
            Console.WriteLine($"{"step",6} {"train",7} {"valid",7} {"lr",9} {"tok/s",7}");

            var optimizer = new AdamW(model.Parameters(), lr, weightDecay: Get(o, "--weight-decay", 0.1f));
            var schedule = LRSchedule.WarmupCosine(lr, warmup, steps);
            var trainer = new Trainer(model, optimizer, schedule);
            trainer.Fit(loader, steps, logEvery, valEvery, log =>
                Console.WriteLine($"{log.Step,6} {log.TrainLoss,7:F3} {log.ValidationLoss,7:F3} {log.LearningRate,9:0.0e+0} {log.TokensPerSecond,7:F0}"));

            var final = trainer.Validate(loader);
            Console.WriteLine();
            Console.WriteLine($"Final validation loss {final:F3} — {(final < bigram ? "below" : "not below")} the bigram baseline ({bigram:F3}), {(final < unigram ? "below" : "not below")} the unigram baseline ({unigram:F3}).");
            Checkpoint.Save(model, tokenizer, output);
            Console.WriteLine($"Saved to {output} ({new FileInfo(output).Length / 1024f / 1024f:F1} MB).");
            return 0;
        }
        catch (Exception ex) when (ex is ArgumentException or FormatException or OverflowException or InvalidOperationException or IOException or InvalidDataException)
        {
            return Fail(ex.Message);
        }
    }

    /// <summary>
    /// Generates text from a saved checkpoint: one forward pass per character, printed as it is produced. The
    /// prompt must be written with characters the model's vocabulary knows (for Tiny Shakespeare: plain
    /// upper and lower case, punctuation, spaces and newlines).
    /// </summary>
    private static int Sample(string[] args)
    {
        try
        {
            var o = Options(args, ["--checkpoint", "--prompt", "--max-tokens", "--temperature", "--top-k", "--top-p", "--seed"]);
            var checkpoint = o.GetValueOrDefault("--checkpoint", "littlelm.lm");
            if (!File.Exists(checkpoint))
            {
                return Fail($"'{checkpoint}' not found. Train one first: dotnet run --project src/LittleLM.Cli -- train");
            }

            var prompt = o.GetValueOrDefault("--prompt", "ROMEO:");
            var maxTokens = Get(o, "--max-tokens", 300);
            var temperature = Get(o, "--temperature", 0.8f);
            var topK = Get(o, "--top-k", 40);
            var topP = Get(o, "--top-p", -1f);
            var seed = Get(o, "--seed", -1);
            var options = new SamplingOptions(temperature, topK > 0 ? topK : null, topP >= 0f ? topP : null);
            var loaded = Checkpoint.Load(checkpoint, new Random(seed >= 0 ? seed : Environment.TickCount));
            var model = loaded.Model;
            var tokenizer = loaded.Tokenizer;

            Console.WriteLine($"{model.Config} — {model.ParameterCount():N0} parameters from {checkpoint}");
            Console.WriteLine(options.Temperature <= 0f
                ? "greedy decoding: always the most likely character"
                : $"temperature {temperature:0.00}{(topK > 0 ? $", top-k {topK}" : "")}{(topP >= 0f ? $", nucleus {topP:0.00}" : "")}, seed {(seed >= 0 ? seed : "from the clock")}");
            Console.WriteLine();

            var clock = System.Diagnostics.Stopwatch.StartNew();
            var text = Generator.Generate(model, tokenizer, prompt, maxTokens, new Random(seed >= 0 ? seed + 1 : Environment.TickCount), options, Console.Write);
            clock.Stop();
            Console.WriteLine();
            Console.WriteLine();
            Console.WriteLine($"{maxTokens} characters in {clock.Elapsed.TotalSeconds:F1} s ({maxTokens / clock.Elapsed.TotalSeconds:F0} characters/s; one forward pass per character, the cost M9 and M10 bring down).");
            return 0;
        }
        catch (Exception ex) when (ex is ArgumentException or FormatException or OverflowException or InvalidOperationException or InvalidDataException)
        {
            return Fail(ex.Message);
        }
    }

    private static int Fail(string message)
    {
        Console.Error.WriteLine(message);
        return 1;
    }

    private static void PrintHelp()
    {
        Console.WriteLine("LittleLM — a little LLM built from scratch in C# (.NET 11)");
        Console.WriteLine();
        Console.WriteLine("Usage: littlelm <command> [options]");
        Console.WriteLine();
        Console.WriteLine("Commands:");
        Console.WriteLine("  inspect     Print a model's structure and parameter count          (milestone M6)");
        Console.WriteLine("  train       Train the model on a text corpus and save a checkpoint (milestone M7)");
        Console.WriteLine("  sample      Generate text from a saved checkpoint                  (milestone M8)");
        Console.WriteLine();
        Console.WriteLine("inspect options (defaults are the reference configuration of docs/DESIGN.md §3.2):");
        Console.WriteLine("  --vocab N        vocabulary size            (65)      --layers N    Transformer blocks      (4)");
        Console.WriteLine("  --context N      maximum context length     (128)     --heads N     attention heads/block   (4)");
        Console.WriteLine("  --d-model N      embedding width           (128)     --d-ff N      MLP hidden width        (4 × d-model)");
        Console.WriteLine();
        Console.WriteLine("train options:");
        Console.WriteLine("  --data PATH      text corpus (data/tiny-shakespeare.txt)       --lr F         peak learning rate      (3e-3)");
        Console.WriteLine("  --steps N        optimisation steps (1000)                        --warmup N     warm-up steps           (100)");
        Console.WriteLine("  --batch N        windows per batch (16)                             --weight-decay F  AdamW decay λ     (0.1)");
        Console.WriteLine("  --reference       the ≈0.8M-parameter reference configuration     --seed N       random seed             (1)");
        Console.WriteLine("                   (default: the ≈80k 'small' configuration)       --log-every N log line every N steps  (50)");
        Console.WriteLine("  --context N --d-model N --layers N --heads N --d-ff N   architecture overrides  --val-every N  validation every N steps (200)");
        Console.WriteLine("  --out PATH        checkpoint to write (littlelm.lm)");
        Console.WriteLine();
        Console.WriteLine("sample options:");
        Console.WriteLine("  --checkpoint PATH  the model to sample from (littlelm.lm)       --temperature F  divide the logits (0.8; 0 = greedy)");
        Console.WriteLine("  --prompt TEXT     the text to continue (\"ROMEO:\")                --top-k N        keep the N best characters  (40; 0 = all)");
        Console.WriteLine("  --max-tokens N    characters to generate (300)                     --top-p F        nucleus: smallest set of characters summing to p (off)");
        Console.WriteLine("  --seed N          seed for the draws (the clock)");
        Console.WriteLine();
        Console.WriteLine("Options:");
        Console.WriteLine("  --version   Print version information");
        Console.WriteLine("  --help      Show this help");
    }
}
