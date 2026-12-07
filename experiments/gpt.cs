#:project ../src/LittleLM.Core/LittleLM.Core.csproj

// Milestone 6 experiment: `dotnet run experiments/gpt.cs`
//
//   1. the reference model: how many parameters, and where they are;
//   2. what an untrained model predicts (nothing yet — M7 fixes that);
//  3. a tiny model overfitting one sentence — with one block and with three, to show that depth is free;
//   4. the cost of one training step on the reference configuration: the baseline M9 will beat.
//
// Needs data/tiny-shakespeare.txt for parts 1 and 4 (see the README for the download command).

using System.Diagnostics;
using LittleLM.Core;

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
var data = tokenizer.Encode(corpus);

// ---- 1. The reference model ----------------------------------------------------------------------

var reference = new Gpt(GptConfig.Reference(tokenizer.VocabSize), new Random(1));
var total = (float)reference.ParameterCount();
Console.WriteLine("1. The reference configuration: where the parameters are");
Console.WriteLine();
Console.WriteLine($"   total {reference.ParameterCount():N0} parameters in {reference.Config}");
foreach (var (name, count) in new[]
{
    ("attention (4 projections per block)", (float)reference.Blocks.Sum(b => b.Attention.ParameterCount())),
    ("mlp (2 matrices per block)", (float)reference.Blocks.Sum(b => b.FeedForward.ParameterCount())),
    ("layer norms", (float)reference.Blocks.Sum(b => b.Norm1.ParameterCount() + b.Norm2.ParameterCount()) + reference.FinalNorm.ParameterCount()),
    ("token + position embeddings", (float)reference.Tokens.ParameterCount() + reference.Positions.ParameterCount()),
    ("logits head", (float)reference.Head.ParameterCount()),
})
{
    Console.WriteLine($"   {name,-36} {count,9:N0}   {100f * count / total,5:F1}%");
}
Console.WriteLine("   (run `dotnet run --project src/LittleLM.Cli -- inspect` for the full table)");
Console.WriteLine();

// ---- 2. An untrained model -----------------------------------------------------------------------

Console.WriteLine("2. An untrained model on Shakespeare characters");
Console.WriteLine();
var rng = new Random(2);
const int sampleContext = 40;
var sample = new int[sampleContext];
var start = rng.Next(data.Length - sampleContext);
Array.Copy(data, start, sample, 0, sampleContext);
var loss = reference.NextTokenLoss(sample, 1)[0];
Console.WriteLine($"   next-token loss on a window of {sampleContext} characters: {loss:F3}   (ln {tokenizer.VocabSize} = {MathF.Log(tokenizer.VocabSize):F3} is 'every symbol equally likely')");
Console.WriteLine($"   the window: \"{tokenizer.Decode(sample).Replace("\n", "⏎")}\"");
Tensor logits;
using (GradMode.NoGrad())
{
    logits = reference.Forward(sample, 1);
}
var predicted = new int[sampleContext];
for (var t = 0; t < sampleContext; t++)
{
    var best = 0;
    for (var c = 1; c < tokenizer.VocabSize; c++)
    {
        if (logits[0, t, c] > logits[0, t, best])
        {
            best = c;
        }
    }

    predicted[t] = best;
}
Console.WriteLine($"   its best guess for the next token at every position: \"{tokenizer.Decode(predicted).Replace("\n", "⏎")}\"");
Console.WriteLine("   A different random symbol at every position: with random weights every logit is within a few tenths of zero,");
Console.WriteLine("   and which one wins is decided by noise, not by anything the model knows.");
Console.WriteLine("   Nothing here knows anything yet; M7 trains it.");
Console.WriteLine();

// ---- 3. Overfit one sentence ---------------------------------------------------------------------

Console.WriteLine("3. A tiny model memorises one sentence — with one block and with three");
Console.WriteLine();
const string sentence = "O Romeo, Romeo! wherefore art thou Romeo?\n";
var sentenceTokenizer = Tokenizer.FromText(sentence);
var ids = sentenceTokenizer.Encode(sentence);
Console.WriteLine($"   \"{sentence.Replace("\n", "⏎")}\"  ({sentenceTokenizer.VocabSize} symbols, {ids.Length} tokens; predicting the next token at {ids.Length - 1} positions)");

static (float[] losses, int[] predicted) Overfit(int[] ids, int vocab, int layers, int steps)
{
    var model = new Gpt(new GptConfig(vocab, ids.Length, 16, layers, 2), new Random(3));
    var optimizer = new Sgd(model.Parameters(), 0.3f);
    var losses = new float[steps];
    for (var i = 0; i < steps; i++)
    {
        foreach (var p in model.Parameters())
        {
            p.ZeroGrad();
        }

        var loss = model.NextTokenLoss(ids, 1);
        losses[i] = loss[0];
        loss.Backward();
        optimizer.Step();
    }

    int[] predicted;
    using (GradMode.NoGrad())
    {
        var logits = model.Forward(ids, 1);
        predicted = new int[ids.Length];
        for (var t = 0; t < ids.Length; t++)
        {
            var best = 0;
            for (var c = 1; c < vocab; c++)
            {
                if (logits[0, t, c] > logits[0, t, best])
                {
                    best = c;
                }
            }

            predicted[t] = best;
        }
    }

    return (losses, predicted);
}

var one = Overfit(ids, sentenceTokenizer.VocabSize, 1, 400);
var three = Overfit(ids, sentenceTokenizer.VocabSize, 3, 400);
Console.WriteLine($"   {"step",6} {"1 block",10} {"3 blocks",10}");
foreach (var step in new[] { 1, 10, 50, 100, 200, 400 })
{
    Console.WriteLine($"   {step,6} {one.losses[step - 1],10:F4} {three.losses[step - 1],10:F4}");
}

Console.WriteLine();
Console.WriteLine($"   after 400 steps the 1-block model predicts, position by position: \"{Decode(one.predicted, sentenceTokenizer)}\"");
Console.WriteLine("   (the same sentence, shifted one token left — the last prediction has no right answer in the input)");
Console.WriteLine();
Console.WriteLine("   Three blocks reach the same place: a little slower over the first hundred steps, indistinguishable by two");
Console.WriteLine("   hundred. Each block adds a small correction to a stream that already carries the embeddings to the head.");
Console.WriteLine("   Without the x + … shortcuts, every extra layer would also have to learn to pass its input through.");
Console.WriteLine();

// ---- 4. The cost of one training step -------------------------------------------------------------

Console.WriteLine("4. One training step on the reference configuration (forward, backward, SGD update)");
Console.WriteLine();
const int batch = 4;
const int context = 128;
var training = new Gpt(GptConfig.Reference(tokenizer.VocabSize), new Random(4));
var trainingOptimizer = new Sgd(training.Parameters(), 0.01f);
var batchIds = new int[batch * context];
var offset = rng.Next(data.Length - context - 1);
Array.Copy(data, offset, batchIds, 0, batchIds.Length);
float Step()
{
    foreach (var p in training.Parameters())
    {
        p.ZeroGrad();
    }

    var l = training.NextTokenLoss(batchIds, batch);
    l.Backward();
    trainingOptimizer.Step();
    return l[0];
}

Step();   // warm-up: JIT and allocation on the first pass
var watch = Stopwatch.StartNew();
var repetitions = 20;
float last = 0;
for (var i = 0; i < repetitions; i++)
{
    last = Step();
}

watch.Stop();
Console.WriteLine($"   batch {batch} × context {context}: {watch.ElapsedMilliseconds / (float)repetitions:F0} ms per step, loss {last:F3}");
Console.WriteLine($"   that is {batch * context:N0} tokens per step, {batch * context * 1000f * repetitions / watch.ElapsedMilliseconds:N0} tokens per second");
Console.WriteLine("   Plain loops, one thread, no SIMD: the number M9 measures itself against.");
Console.WriteLine();

static string Decode(int[] ids, Tokenizer tokenizer) => string.Concat(tokenizer.Decode(ids).Select(c => c == '\n' ? "⏎" : c.ToString()));
