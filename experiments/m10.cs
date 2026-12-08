#:project ../src/LittleLM.Core/LittleLM.Core.csproj

// Milestone 10 experiment: `dotnet run -c Release experiments/m10.cs [checkpoint]`
//
//   1. does the KV cache generate the same text as the M8 whole-window loop?
//   2. how much faster is it while the absolute-position window has not filled?
//   3. what happens once it is full and the cache must fall back to whole windows?
//   4. what are the model's held-out loss, perplexity, top-1 accuracy and strategy statistics?
//
// The checkpoint defaults to littlelm.lm (train it first with the CLI). Everything runs on the
// last 10 % of Tiny Shakespeare for evaluation, exactly like Trainer.Validate.

using System.Diagnostics;
using LittleLM.Core;

var checkpoint = args.Length > 0 ? args[0] : "littlelm.lm";
if (!File.Exists(checkpoint))
{
    Console.WriteLine($"{checkpoint} not found; train it with `dotnet run --project src/LittleLM.Cli -- train`.");
    return;
}

var loaded = Checkpoint.Load(checkpoint, new Random(0));
var model = loaded.Model;
var tokenizer = loaded.Tokenizer;
Console.WriteLine($"{checkpoint}: {model.Config}, {model.ParameterCount():N0} parameters");
Console.WriteLine();

// ---- 1. Correctness ----------------------------------------------------------------

const string prompt = "ROMEO:";
const int shortTokens = 40;
var plain = Generator.Generate(model, tokenizer, prompt, shortTokens, new Random(7), SamplingOptions.Greedy, useKvCache: false);
var cached = Generator.Generate(model, tokenizer, prompt, shortTokens, new Random(7), SamplingOptions.Greedy, useKvCache: true);
Console.WriteLine("1. The cache must not change the text");
Console.WriteLine($"   greedy, {shortTokens} characters: {(plain == cached ? "identical" : "DIFFERENT")}");
Console.WriteLine($"   \"{Show(plain[..Math.Min(plain.Length, 90)])}\"");
Console.WriteLine();

// ---- 2. No fallback: cache window still has room -----------------------------------

var inWindow = model.Config.ContextLength - tokenizer.Encode(prompt).Length;
Console.WriteLine($"2. One prompt, {inWindow} characters (prefill + cached decode only; no sliding)");
Measure("whole window", useKvCache: false);
Measure("KV cache", useKvCache: true);
Console.WriteLine();

// ---- 3. Long generation: the absolute-position fallback -----------------------------

const int longTokens = 200;
Console.WriteLine($"3. {longTokens} characters: the cache fills at context {model.Config.ContextLength} and then slides");
Measure("whole window", useKvCache: false, longTokens);
Measure("KV cache + fallback", useKvCache: true, longTokens);
Console.WriteLine();

// ---- 4. Evaluation and sampling strategies -----------------------------------------

var corpus = File.ReadAllText("data/tiny-shakespeare.txt");
var loader = new DataLoader(tokenizer.Encode(corpus), model.Config.ContextLength, 16, new Random(0));
var evaluation = Evaluator.Evaluate(model, loader);
Console.WriteLine("4. Held-out evaluation (the same fixed windows as Trainer.Validate)");
Console.WriteLine($"   {evaluation.Tokens:N0} positions in {evaluation.Batches} batches: loss {evaluation.MeanLoss:F4}, " +
                  $"perplexity {evaluation.Perplexity:F3}, top-1 accuracy {evaluation.Top1Accuracy:P2}");
Console.WriteLine();

var strategies = new (string, SamplingOptions)[]
{
    ("greedy", SamplingOptions.Greedy),
    ("T=0.8, top-k 40", new SamplingOptions(0.8f, TopK: 40)),
    ("T=0.8, top-p 0.9", new SamplingOptions(0.8f, TopP: 0.9f)),
    ("T=1.0", new SamplingOptions()),
    ("T=1.5", new SamplingOptions(1.5f)),
};
Console.WriteLine("   sampling comparison, 100 characters each, seed 1");
Console.WriteLine($"   {"strategy",-18} {"chars/s",9} {"distinct",9} {"bigram repeat",14}");
foreach (var run in SamplingComparison.Run(model, tokenizer, prompt, 100, seed: 1, strategies))
{
    Console.WriteLine($"   {run.Name,-18} {run.TokensPerSecond,9:F0} {run.DistinctTokens,9} {run.RepeatedBigramFraction,14:P0}");
}

void Measure(string name, bool useKvCache, int? tokens = null)
{
    var count = tokens ?? inWindow;
    GenerationReport? report = null;
    // Best of three: the numbers in the design document are the same style of measurement as M9.
    var best = double.MaxValue;
    for (var run = 0; run < 3; run++)
    {
        var clock = Stopwatch.StartNew();
        _ = Generator.Generate(model, tokenizer, prompt, count, new Random(7), SamplingOptions.Greedy,
            useKvCache: useKvCache, onReport: r => report = r);
        clock.Stop();
        best = Math.Min(best, clock.Elapsed.TotalMilliseconds);
    }

    var r = report!.Value;
    Console.WriteLine($"   {name,-20} {best,8:F1} ms  {count * 1000 / best,8:F0} chars/s   " +
                      $"prefill {r.PrefillTokens}, cached {r.CachedDecodeTokens}, whole-window {r.WholeWindowTokens}");
}

static string Show(string text) => text.Replace("\n", "⏎", StringComparison.Ordinal);