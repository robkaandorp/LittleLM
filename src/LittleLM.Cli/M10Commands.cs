using LittleLM.Core;

namespace LittleLM.Cli;

/// <summary>
/// Milestone 10 commands: evaluate a checkpoint, import a nanoGPT checkpoint into LittleLM's
/// format, and compare sampling strategies on a checkpoint.
/// </summary>
public static partial class Program
{
    private static int Evaluate(string[] args)
    {
        try
        {
            var o = Options(args, ["--checkpoint", "--data", "--batch"]);
            var checkpoint = o.GetValueOrDefault("--checkpoint", "littlelm.lm");
            var data = o.GetValueOrDefault("--data", "data/tiny-shakespeare.txt");
            if (!File.Exists(checkpoint)) return Fail($"'{checkpoint}' not found.");
            if (!File.Exists(data)) return Fail($"'{data}' not found.");

            var loaded = Checkpoint.Load(checkpoint, new Random(0));
            var tokenizer = loaded.Tokenizer;
            var text = File.ReadAllText(data);
            foreach (var c in text)
            {
                if (!tokenizer.Characters.Contains(c))
                {
                    return Fail($"The corpus contains '{c}', which is not in the checkpoint vocabulary.");
                }
            }
            var loader = new DataLoader(tokenizer.Encode(text), loaded.Model.Config.ContextLength,
                Get(o, "--batch", 16), new Random(0));
            var result = Evaluator.Evaluate(loaded.Model, loader);
            Console.WriteLine($"{checkpoint} — {loaded.Model.Config}");
            Console.WriteLine($"held-out tokens {result.Tokens:N0} in {result.Batches} batches");
            Console.WriteLine($"mean loss {result.MeanLoss:F4}; perplexity {result.Perplexity:F3}; top-1 accuracy {result.Top1Accuracy:P2}");
            return 0;
        }
        catch (Exception ex) when (ex is ArgumentException or FormatException or OverflowException or InvalidOperationException or IOException or InvalidDataException)
        {
            return Fail(ex.Message);
        }
    }

    private static int Import(string[] args)
    {
        try
        {
            var o = Options(args, ["--checkpoint", "--meta", "--out"]);
            var ckpt = o.GetValueOrDefault("--checkpoint", "ckpt.pt");
            var meta = o.GetValueOrDefault("--meta", "meta.pkl");
            var output = o.GetValueOrDefault("--out", "littlelm.lm");
            if (!File.Exists(ckpt)) return Fail($"'{ckpt}' not found.");
            if (!File.Exists(meta)) return Fail($"'{meta}' not found.");

            var imported = NanoGptCheckpoint.Load(ckpt, meta, new Random(0));
            Checkpoint.Save(imported.Model, imported.Tokenizer, output);
            Console.WriteLine($"Imported {imported.Model.ParameterCount():N0} parameters from {ckpt}");
            Console.WriteLine(imported.Model.Config.ToString());
            Console.WriteLine($"Vocabulary: {imported.Tokenizer.VocabSize} characters from {meta}");
            Console.WriteLine($"Saved to {output} ({new FileInfo(output).Length / 1024f / 1024f:F1} MB)");
            return 0;
        }
        catch (Exception ex) when (ex is ArgumentException or FormatException or OverflowException or InvalidOperationException or IOException or InvalidDataException or NotSupportedException)
        {
            return Fail(ex.Message);
        }
    }

    private static int CompareSampling(string[] args)
    {
        try
        {
            var o = Options(args, ["--checkpoint", "--prompt", "--max-tokens", "--seed"]);
            var checkpoint = o.GetValueOrDefault("--checkpoint", "littlelm.lm");
            if (!File.Exists(checkpoint)) return Fail($"'{checkpoint}' not found.");
            var prompt = o.GetValueOrDefault("--prompt", "ROMEO:");
            var maxTokens = Get(o, "--max-tokens", 100);
            var seed = Get(o, "--seed", 1);
            var loaded = Checkpoint.Load(checkpoint, new Random(0));
            var strategies = new (string, SamplingOptions)[]
            {
                ("greedy", SamplingOptions.Greedy),
                ("T=0.8, top-k 40", new SamplingOptions(0.8f, TopK: 40)),
                ("T=0.8, top-p 0.9", new SamplingOptions(0.8f, TopP: 0.9f)),
                ("T=1.0", new SamplingOptions()),
                ("T=1.5", new SamplingOptions(1.5f)),
            };
            var runs = SamplingComparison.Run(loaded.Model, loaded.Tokenizer, prompt, maxTokens, seed, strategies);
            Console.WriteLine($"{prompt} → {maxTokens} characters per strategy, seed {seed}");
            Console.WriteLine($"{"strategy",-18} {"chars/s",9} {"distinct",9} {"bigram repeat",14}  text");
            foreach (var run in runs)
            {
                var shown = run.Text.Replace("\n", "⏎");
                if (shown.Length > 48) shown = shown[..48] + "…";
                Console.WriteLine($"{run.Name,-18} {run.TokensPerSecond,9:F0} {run.DistinctTokens,9} {run.RepeatedBigramFraction,14:P0}  {shown}");
            }
            return 0;
        }
        catch (Exception ex) when (ex is ArgumentException or FormatException or OverflowException or InvalidOperationException or IOException or InvalidDataException)
        {
            return Fail(ex.Message);
        }
    }
}
