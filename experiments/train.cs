#:project ../src/LittleLM.Core/LittleLM.Core.csproj
using System.Diagnostics;
using LittleLM.Core;

// Milestone 7 experiment: `dotnet run experiments/train.cs`
//
//   1. the corpus, the train/validation split, and the two baselines every model has to beat;
//   2. sanity check one — overfit a single batch: can the model learn at all?
//   3. sanity check two — train on the corpus: does the loss fall, and does it fall on text the model
//      never trained on? (The loss curve, drawn in characters.)
//   4. what a trained model says (greedy decoding — the sampler with temperature and top-k is M8);
//   5. the same steps with plain SGD, for comparison: why the optimiser matters.
//
// Needs data/tiny-shakespeare.txt (see the README for the download command). Runs in about a minute.

var path = Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "data", "tiny-shakespeare.txt");
if (!File.Exists(path))
{
    path = "data/tiny-shakespeare.txt";
}

if (!File.Exists(path))
{
    Console.WriteLine("data/tiny-shakespeare.txt not found. Download it with:");
    Console.WriteLine("  curl -o data/tiny-shakespeare.txt https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt");
    return;
}

var corpus = File.ReadAllText(path);
var tokenizer = Tokenizer.FromText(corpus);
var ids = tokenizer.Encode(corpus);

// ---- 1. The corpus and its baselines -----------------------------------------------------------------

// The "small" configuration: about a tenth of the reference model, so a step costs 0.2 s instead of 2 s.
var config = GptConfig.Small(tokenizer.VocabSize);
const int batch = 16;
const int steps = 200;
var loader = new DataLoader(ids, config.ContextLength, batch, new Random(1));
var train = ids.AsSpan(0, loader.TrainEnd).ToArray();
var validation = ids.AsSpan(loader.TrainEnd).ToArray();
var unigram = Baselines.UnigramLoss(train, validation, tokenizer.VocabSize);
var bigram = Baselines.BigramLoss(train, validation, tokenizer.VocabSize);

Console.WriteLine("1. The corpus, and the two models it has to beat");
Console.WriteLine();
Console.WriteLine($"   {corpus.Length:N0} characters, {tokenizer.VocabSize} symbols: the first {loader.TrainEnd:N0} tokens are trained on, the last {loader.ValidationTokens:N0} only measured on");
Console.WriteLine($"   a model that knows how common each symbol is (unigram):    loss {unigram:F3}");
Console.WriteLine($"   a model that knows the previous symbol (bigram):            loss {bigram:F3}");
Console.WriteLine($"   a model that knows nothing (every symbol equally likely):  loss ln {tokenizer.VocabSize} = {MathF.Log(tokenizer.VocabSize):F3}");
Console.WriteLine("   The loss is the mean negative log-probability the model assigns to the next character, so");
Console.WriteLine("   lower is better — and the baselines are not neural networks, just letter counts, so they");
Console.WriteLine("   are cheap to beat and embarrassing not to.");
Console.WriteLine();

// ---- 2. Sanity check one: overfit one batch -----------------------------------------------------------------

Console.WriteLine("2. Sanity check one — overfit a single batch");
Console.WriteLine();
var overfitModel = new Gpt(config, new Random(2));
var overfit = new Trainer(overfitModel, new AdamW(overfitModel.Parameters(), 3e-3f));
var fixedBatch = new DataLoader(ids, 32, 4, new Random(6)).NextBatch();   // 4 windows of 32: the same architecture, a batch small enough to memorise quickly
var before = overfitModel.LossOn(fixedBatch)[0];
var watch = Stopwatch.StartNew();
var after = overfit.OverfitBatch(fixedBatch, 100);
Console.WriteLine($"   4 windows of 32 characters, {overfitModel.ParameterCount():N0} parameters, 100 steps of AdamW ({watch.ElapsedMilliseconds / 1000f:F1} s):");
Console.WriteLine($"   loss {before:F3} → {after:F4}. The model can memorise a batch it is shown 100 times,");
Console.WriteLine("   so the wiring is right: whatever goes wrong later is not a bug in a layer.");
Console.WriteLine();

// ---- 3. Sanity check two: train on the corpus -----------------------------------------------------------------

Console.WriteLine($"3. Train on the corpus — {steps} steps of {batch} × {config.ContextLength} characters, AdamW (lr 3e-3, warm-up 100, cosine decay)");
Console.WriteLine();
var model = new Gpt(config, new Random(3));
var trainer = new Trainer(model, new AdamW(model.Parameters(), 3e-3f), LRSchedule.WarmupCosine(3e-3f, 100, steps));
var logs = trainer.Fit(loader, steps, logEvery: 20, validateEvery: 40, onLog: log =>
{
    var heldOut = log.ValidationLoss is float v ? $"      held-out {v:F3}{(v < unigram ? "  (below the unigram baseline)" : "")}{(v < bigram ? "  (below the bigram baseline)" : "")}" : "";
    Console.WriteLine($"   step {log.Step,4}   loss {log.TrainLoss:F3}   lr {log.LearningRate:0.0e+0}   {log.TokensPerSecond,5:F0} characters/s{heldOut}");
});
var final = trainer.Validate(loader);
var seen = LossOnRandomTrainingWindows(model, loader, 40);
Console.WriteLine();
Console.WriteLine($"   after {steps} steps the loss is {seen:F3} on training text and {final:F3} on text the model never saw:");
Console.WriteLine($"   {final / MathF.Log(tokenizer.VocabSize):P0} of \"knowing nothing\", {(final < bigram ? "below" : "above")} the bigram baseline, a perplexity of {MathF.Exp(final):F1}");
Console.WriteLine($"   (perplexity e^loss: on average the model is as uncertain as if it chose between {MathF.Exp(final):F1} equally likely symbols).");
Console.WriteLine("   The two losses move together; a training loss that keeps falling while the held-out loss rises is");
Console.WriteLine("   overfitting — the signal to stop, or to regularise (D-036).");
Console.WriteLine();
Console.WriteLine("   The loss curve: '*' is the loss on training batches, 'o' the loss on the held-out text:");
Console.WriteLine();
foreach (var line in Plot(logs, unigram, bigram))
{
    Console.WriteLine("   " + line);
}

Console.WriteLine();

// ---- 4. What the trained model says -----------------------------------------------------------------

Console.WriteLine("4. What the trained model says");
Console.WriteLine();
const string prompt = "ROMEO:";
Console.WriteLine("   Greedy decoding — always the most likely next character:");
Console.WriteLine("   " + (prompt + Generate(model, tokenizer, prompt, 200, temperature: null, new Random(7))).Replace("\n", "\n   "));
Console.WriteLine();
Console.WriteLine("   Sampling — the same model, drawing each character from its distribution (a preview of M8's sampler):");
Console.WriteLine("   " + (prompt + Generate(model, tokenizer, prompt, 200, temperature: 0.8f, random: new Random(8))).Replace("\n", "\n   "));
Console.WriteLine();
Console.WriteLine("   Spelling, line breaks and speaker names are the easy statistics; words that mean anything need many");
Console.WriteLine("   more steps. The most likely continuation of \"The\" after 200 steps is \"the\" — and greedy decoding never");
Console.WriteLine("   leaves the beaten path, so it repeats. Drawing from the distribution does, at the price of stranger mistakes.");
Console.WriteLine();

// ---- 5. The same steps with plain SGD -----------------------------------------------------------------

Console.WriteLine("5. The same 150 steps with plain SGD at four learning rates, next to AdamW — why the optimiser matters");
Console.WriteLine();
Console.WriteLine($"   {"optimiser",-16} {"step 50",8} {"step 100",9} {"step 150",9} {"held-out",9}");
var smallLoader = new DataLoader(ids, 32, 4, new Random(1));
var smallConfig = new GptConfig(tokenizer.VocabSize, 32, 32, 1, 4, 64);
foreach (var (name, make) in new (string, Func<Gpt, Trainer>)[]
{
    ("SGD, lr 0.01", m => new Trainer(m, new Sgd(m.Parameters(), 0.01f))),
    ("SGD, lr 0.1", m => new Trainer(m, new Sgd(m.Parameters(), 0.1f))),
    ("SGD, lr 1.0", m => new Trainer(m, new Sgd(m.Parameters(), 1f))),
    ("SGD, lr 10", m => new Trainer(m, new Sgd(m.Parameters(), 10f))),
    ("AdamW, lr 3e-3", m => new Trainer(m, new AdamW(m.Parameters(), 3e-3f))),
})
{
    var small = make(new Gpt(smallConfig, new Random(5)));
    var losses = new List<float>();
    string heldOut;
    try
    {
        for (var step = 1; step <= 150; step++)
        {
            losses.Add(small.Step(smallLoader.NextBatch(), step - 1));
        }

        heldOut = small.Validate(smallLoader).ToString("F3");
    }
    catch (InvalidOperationException ex)
    {
        heldOut = "diverged";
        Console.WriteLine($"   ({name}: {ex.Message})");
    }

    string At(int step) => losses.Count >= step ? losses.Skip(step - 10).Take(10).Average().ToString("F3") : "—";
    Console.WriteLine($"   {name,-16} {At(50),8} {At(100),9} {At(150),9} {heldOut,9}");
}

Console.WriteLine();
Console.WriteLine("   Adam's step barely depends on the size of the gradient — every parameter moves about lr per step —");
Console.WriteLine("   so one learning rate suits embeddings, biases and matrices at once. SGD moves in proportion to each");
Console.WriteLine("   gradient: too small and little moves in 150 steps, too large and the loss runs away to infinity. The"
Console.WriteLine("   The trainer stops on the first non-finite loss and says so, instead of logging NaN for the rest of the run.");

// ---- helpers -----------------------------------------------------------------

/// <summary>The model's loss on random windows of the *training* text, measured after training.</summary>
static float LossOnRandomTrainingWindows(Gpt model, DataLoader loader, int batches)
{
    using var _ = GradMode.NoGrad();
    double total = 0;
    var count = 0;
    for (var i = 0; i < batches; i++)
    {
        var batch = loader.NextBatch();
        total += model.LossOn(batch)[0] * batch.Positions;
        count += batch.Positions;
    }

    return (float)(total / count);
}

/// <summary>
/// Generates <paramref name="characters"/> characters from <paramref name="prompt"/>: the arg-max every time
/// when <paramref name="temperature"/> is null, otherwise a draw from softmax(logits / temperature). A
/// preview of M8's sampler, which adds top-k and nucleus filtering and runs without building a graph per step.
/// </summary>
static string Generate(Gpt model, Tokenizer tokenizer, string prompt, int characters, float? temperature, Random? random)
{
    var ids = new List<int>(tokenizer.Encode(prompt));
    var generated = new System.Text.StringBuilder();
    using var _ = GradMode.NoGrad();
    for (var i = 0; i < characters; i++)
    {
        var window = ids.TakeLast(model.Config.ContextLength).ToArray();
        var logits = model.Forward(window, 1);
        var last = (window.Length - 1) * model.Config.VocabSize;
        int next;
        if (temperature is null)
        {
            next = 0;
            for (var c = 1; c < model.Config.VocabSize; c++)
            {
                if (logits.Data[last + c] > logits.Data[last + next])
                {
                    next = c;
                }
            }
        }
        else
        {
            var scaled = new Tensor(1, model.Config.VocabSize);   // a flat copy: Softmax normalises over the whole tensor (D-012)
            for (var c = 0; c < model.Config.VocabSize; c++)
            {
                scaled.Data[c] = logits.Data[last + c] / temperature.Value;
            }

            var probabilities = TensorMath.Softmax(scaled).Data;
            var pick = random!.NextDouble();
            next = model.Config.VocabSize - 1;
            for (var c = 0; c < next; c++)
            {
                pick -= probabilities[c];
                if (pick <= 0)
                {
                    next = c;
                    break;
                }
            }
        }

        ids.Add(next);
        generated.Append(tokenizer.CharOf(next));
    }

    return generated.ToString();
}

/// <summary>A loss curve as text: one character per logged point, 10 rows between the first loss and 2.0.</summary>
static List<string> Plot(List<TrainLog> logs, float unigram, float bigram)
{
    const int width = 64;
    const int height = 10;
    var top = MathF.Ceiling(logs[0].TrainLoss * 2) / 2;
    const float bottom = 2f;
    var grid = new char[height, width];
    for (var r = 0; r < height; r++)
    {
        for (var c = 0; c < width; c++)
        {
            grid[r, c] = ' ';
        }
    }

    int Column(int step) => (int)Math.Round((step - 1) * (width - 1) / (float)(logs[^1].Step - 1));
    int Row(float loss) => Math.Clamp((int)Math.Round((top - loss) / (top - bottom) * (height - 1)), 0, height - 1);
    foreach (var log in logs)
    {
        grid[Row(log.TrainLoss), Column(log.Step)] = '*';
        if (log.ValidationLoss is float v)
        {
            var row = Row(v);
            grid[row, Column(log.Step)] = grid[row, Column(log.Step)] == '*' ? '#' : 'o';
        }
    }

    var lines = new List<string>();
    var perRow = (top - bottom) / (height - 1);
    for (var r = 0; r < height; r++)
    {
        var loss = top - perRow * r;
        var marker = Math.Abs(loss - unigram) < perRow / 2 ? "  ← unigram baseline" : Math.Abs(loss - bigram) < perRow / 2 ? "  ← bigram baseline" : "";
        var cells = new char[width];
        for (var c = 0; c < width; c++)
        {
            cells[c] = grid[r, c];
        }

        lines.Add($"{loss,5:F2} │{new string(cells)}{marker}");
    }

    lines.Add("      └" + new string('─', width) + " step");
    var numbers = new char[width];
    for (var c = 0; c < width; c++)
    {
        numbers[c] = ' ';
    }

    foreach (var step in new[] { 1, 50, 100, 150, 200 }.Where(s => s <= logs[^1].Step))
    {
        var text = step.ToString();
        text.CopyTo(0, numbers, Math.Min(Column(step), width - text.Length), text.Length);
    }

    lines.Add("       " + new string(numbers));
    lines.Add("       ('*' training batches, 'o' held-out text, '#' both in one cell)");
    return lines;
}
