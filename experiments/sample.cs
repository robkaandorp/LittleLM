#:project ../src/LittleLM.Core/LittleLM.Core.csproj
using System.Diagnostics;
using LittleLM.Core;

// Milestone 8 experiment: `dotnet run experiments/sample.cs`
//
//   1. what the model wants to say next: its distribution after a prompt, before and after temperature;
//   2. the same prompt and the same seed under each sampling strategy — what each knob does to the text;
//   3. why filter: how many characters top-k and the nucleus keep at each step;
//   4. the cost of generation: one cached position per character since M10.
//
// Uses littlelm.lm when it exists (train it with the CLI); otherwise trains a tiny model here first.

var checkpointPath = "littlelm.lm";
Gpt model = null!;
Tokenizer tokenizer = null!;
try
{
    var loaded = File.Exists(checkpointPath) ? Checkpoint.Load(checkpointPath, new Random(0)) : null;
    if (loaded is not null)
    {
        Console.WriteLine($"Loaded {loaded.Model.ParameterCount():N0} parameters from {checkpointPath}");
    }

    model = loaded?.Model!;
    tokenizer = loaded?.Tokenizer!;
}
catch (InvalidDataException ex)
{
    Console.WriteLine(ex.Message);
}

if (model is null)
{
    Console.WriteLine("Training a small model here first (100 steps, about 10 seconds) instead.");
    Console.WriteLine("For text worth reading, run `dotnet run --project src/LittleLM.Cli -- train` and come back.");
    var corpus = File.ReadAllText("data/tiny-shakespeare.txt");
    tokenizer = Tokenizer.FromText(corpus);
    var corpusIds = tokenizer.Encode(corpus);
    var loader = new DataLoader(corpusIds, 32, 4, new Random(1));
    model = new Gpt(new GptConfig(tokenizer.VocabSize, 32, 32, 1, 4, 64), new Random(3));
    new Trainer(model, new AdamW(model.Parameters(), 3e-3f), LRSchedule.WarmupCosine(3e-3f, 20, 100)).Fit(loader, 100);
}

const string prompt = "ROMEO:";
const int length = 200;

// ---- 1. The distribution after the prompt -----------------------------------------------------------------

Console.WriteLine();
Console.WriteLine($"1. What the model wants to say next, after \"{prompt}\" — its top eight characters at three temperatures");
Console.WriteLine();
var ids = tokenizer.Encode(prompt);
foreach (var temperature in new[] { 0.3f, 1f, 1.5f })
{
    var p = Generator.NextTokenDistribution(model, ids, new SamplingOptions(Temperature: temperature));
    var top = Enumerable.Range(0, p.Length).OrderByDescending(i => p[i]).Take(8);
    var cells = top.Select(i => $"{Show(tokenizer.CharOf(i))} {p[i]:P1}");
    Console.WriteLine($"   T = {temperature,3:F1}:   {string.Join("   ", cells),70}");
    Console.WriteLine($"             entropy {Entropy(p):F2} nats: as if choosing between {MathF.Exp(Entropy(p)):F1} equally likely characters");
}

Console.WriteLine();
Console.WriteLine("   After a speaker's name the model is nearly certain of a newline; inside a word it is far less so. The");
Console.WriteLine("   temperature does not change the order of the candidates, only how decisive the choice between them is.");
Console.WriteLine();

// ---- 2. Strategies -----------------------------------------------------------------

Console.WriteLine($"2. The same prompt and the same seed under each strategy ({length} characters each)");
Console.WriteLine();
foreach (var (name, options) in new (string, SamplingOptions)[]
{
    ("greedy (arg-max, the most likely every time)", SamplingOptions.Greedy),
    ("temperature 0.3 — cold, nearly greedy", new SamplingOptions(Temperature: 0.3f)),
    ("temperature 0.8 (the CLI default), top-k 40", new SamplingOptions(Temperature: 0.8f, TopK: 40)),
    ("temperature 1.0 — the model as it is", new SamplingOptions()),
    ("temperature 1.5 — hot", new SamplingOptions(Temperature: 1.5f)),
    ("top-k 1 — exactly one candidate", new SamplingOptions(Temperature: 0.8f, TopK: 1)),
    ("top-k 5 — five candidates, however unlikely", new SamplingOptions(Temperature: 0.8f, TopK: 5)),
    ("nucleus 0.9 — however many candidates reach 90 %", new SamplingOptions(Temperature: 0.8f, TopP: 0.9f)),
})
{
    var text = Generator.Generate(model, tokenizer, prompt, length, new Random(42), options);
    Console.WriteLine($"   {name}");
    Console.WriteLine($"   \"{text.Replace("\n", "⏎")}\"");
    Console.WriteLine();
}

// ---- 3. How many candidates each filter keeps -----------------------------------------------------------------

Console.WriteLine("3. How many candidates each filter keeps, step by step along a greedy continuation (the model's confidence varies)");
Console.WriteLine();
var counts = new List<(int topK, int nucleus)>();
var greedyIds = new List<int>(ids);
for (var step = 0; step < 30; step++)
{
    var window = greedyIds.TakeLast(model.Config.ContextLength).ToArray();
    var last = LastRowLogits(model, window);
    var byTopK = Sampler.Probabilities(last, new SamplingOptions(TopK: 40)).Count(p => p > 0f);
    var byNucleus = Sampler.Probabilities(last, new SamplingOptions(TopP: 0.9f)).Count(p => p > 0f);
    counts.Add((byTopK, byNucleus));
    greedyIds.Add(Sampler.ArgMax(last));
}

Console.WriteLine("   step   top-k 40 kept   nucleus 0.9 kept");
for (var i = 0; i < counts.Count; i++)
{
    Console.WriteLine($"   {i + 1,5} {counts[i].topK,12} {counts[i].nucleus,16}");
}

var average = counts.Average(c => c.nucleus);
Console.WriteLine();
Console.WriteLine($"   Top-k keeps 40 candidates whether the model is sure (it would have picked one of two) or lost (it needs all 40).");
Console.WriteLine($"   The nucleus keeps {average:F1} candidates on average here: fewer when the next character is obvious (after a \"q\"),");
Console.WriteLine($"   more when the model is guessing. That is the difference: a fixed cut against an adaptive one.");
Console.WriteLine();

// ---- 4. The cost -----------------------------------------------------------------

var clock = Stopwatch.StartNew();
Generator.Generate(model, tokenizer, prompt, 300, new Random(1), new SamplingOptions(Temperature: 0.8f, TopK: 40));
clock.Stop();
Console.WriteLine($"4. The cost: 300 characters in {clock.Elapsed.TotalSeconds:F1} s, {300 / clock.Elapsed.TotalSeconds:F0} characters per second");
Console.WriteLine($"   Since M10 the prompt is prefilled once and each new character attends to the cached keys/values");
Console.WriteLine($"   of the last {model.Config.ContextLength} tokens, so the cost per character is one position, not one window — see");
Console.WriteLine($"   experiments/m10.cs. Generation is still sequential: training is parallel over positions, generation is not.");

static float[] LastRowLogits(Gpt model, int[] window)
{
    using var _ = GradMode.NoGrad();
    var logits = model.Forward(window, 1);
    var vocab = model.Config.VocabSize;
    return logits.Data.AsSpan(logits.Data.Length - vocab, vocab).ToArray();
}

static string Show(char c) => c == '\n' ? "⏎" : c == ' ' ? "␣" : c.ToString();
static float Entropy(float[] p)
{
    var h = 0f;
    foreach (var v in p)
    {
        h -= v > 0f ? v * MathF.Log(v) : 0f;
    }

    return h;
}
