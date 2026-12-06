#:project ../src/LittleLM.Core/LittleLM.Core.csproj

// Milestone 4 experiment: `dotnet run experiments/embeddings.cs`
//
//   1. the tokenizer: text becomes integers, and back;
//   2. embeddings: integers become vectors — by lookup, and (identically) as one-hot · table;
//   3. positions: why a model without them cannot tell "ab" from "ba".
//
// Needs data/tiny-shakespeare.txt (see the README for the download command).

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

// ---- 1. Tokenizer -------------------------------------------------------------------------------

var tokenizer = Tokenizer.FromText(corpus);
Console.WriteLine($"{tokenizer}  (from {corpus.Length:N0} characters)");
Console.WriteLine();

const string line = "O Romeo, Romeo! wherefore art thou Romeo?";
var ids = tokenizer.Encode(line);

Console.WriteLine($"text    : {line}");
Console.WriteLine($"ids     : [{string.Join(", ", ids)}]            (one number per character; the model will only ever see these)");
Console.WriteLine($"decoded : {tokenizer.Decode(ids)}");
Console.WriteLine();

var counts = new int[tokenizer.VocabSize];
foreach (var id in tokenizer.Encode(corpus))
{
    counts[id]++;
}

Console.WriteLine("Most frequent symbols:");
foreach (var (id, count) in counts.Select((c, i) => (i, c)).OrderByDescending(x => x.Item2).Take(6))
{
    var c = tokenizer.CharOf(id);
    Console.WriteLine($"  id {id,3}  {(char.IsControl(c) ? $"U+{(int)c:X4}" : $"'{c}'"),-8} {count,9:N0}  {100f * count / corpus.Length,5:F1}%");
}

// ---- 2. Embeddings ------------------------------------------------------------------------------

const int dim = 128;
var embedding = new Embedding(tokenizer.VocabSize, dim, new Random(42));
var positions = new PositionalEmbedding(256, dim, new Random(43));

Console.WriteLine();
Console.WriteLine($"Token embedding table      : {embedding.Table.Describe(),14}  = {embedding.ParameterCount(),7:N0} parameters");
Console.WriteLine($"Positional embedding table : {positions.Table.Table.Describe(),14}  = {positions.ParameterCount(),7:N0} parameters   (256-token context)");
Console.WriteLine();

var row = embedding.Forward(tokenizer.Encode("R"), 1);
Console.WriteLine($"Untrained embedding of 'R' (first 8 of {dim} numbers): [{string.Join(", ", row.Data.Take(8).Select(v => v.ToString("0.000")))}]");
Console.WriteLine("Random noise for now. After training (M7) nearby vectors will mean nearby roles; today they mean nothing.");

// The same lookup as a linear layer: one-hot · table.
var word = tokenizer.Encode("ROMEO:");
var byLookup = embedding.Forward(word, word.Length);
var byMatmul = embedding.ForwardAsOneHot(word);
var maxDiff = 0f;
for (var i = 0; i < byLookup.Length; i++)
{
    maxDiff = MathF.Max(maxDiff, MathF.Abs(byLookup.Data[i] - byMatmul.Data[i]));
}

Console.WriteLine();
Console.WriteLine($"'ROMEO:' by lookup vs one-hot · table: largest difference {maxDiff:G3}  (float rounding; mathematically identical)");

// ---- 3. Why positions matter --------------------------------------------------------------------

// A toy "model": embed (+ positions), project each position. Two ways of reading it:
//   pooled  — average over positions (a symmetric "bag of characters" readout);
//   per slot — the output vector at one position.
var head = new Linear(dim, 2, new Random(44));
using (GradMode.NoGrad())
{
    Tensor PerSlot(int[] tokens, bool withPositions)
    {
        var x = embedding.Forward(tokens, tokens.Length);
        if (withPositions)
        {
            x = x + positions.Forward(tokens.Length);
        }

        return TensorMath.MatMul(x, head.Weight);
    }

    Tensor Pooled(int[] tokens, bool withPositions) => PerSlot(tokens, withPositions).Mean(0);

    Console.WriteLine();
    Console.WriteLine("The same letters in a different order, 'ab' vs 'ba':");
    Console.WriteLine();
    Console.WriteLine("Pooled (mean over positions) readout:");
    foreach (var withPos in new[] { false, true })
    {
        var oa = Pooled(tokenizer.Encode("ab"), withPos);
        var ob = Pooled(tokenizer.Encode("ba"), withPos);
        Console.WriteLine($"  {(withPos ? "with   " : "without")} positions: 'ab' → [{oa[0],9:G5}, {oa[1],9:G5}]   'ba' → [{ob[0],9:G5}, {ob[1],9:G5}]   {(MathF.Abs(oa[0] - ob[0]) < 1e-6f ? "identical" : "different")}");
    }

    Console.WriteLine("  → A mean is symmetric: positions add the same vectors whatever the order, so pooling cannot see order.");
    Console.WriteLine();

    Console.WriteLine("Per-slot readout — the output for the letter 'a':");
    var aSlot0 = PerSlot(tokenizer.Encode("ab"), false).Data.AsSpan(0, 2).ToArray();
    var aSlot1 = PerSlot(tokenizer.Encode("ba"), false).Data.AsSpan(2, 2).ToArray();
    Console.WriteLine($"  without positions: 'a' in slot 0 → [{aSlot0[0],9:G5}, {aSlot0[1],9:G5}],  in slot 1 → [{aSlot1[0],9:G5}, {aSlot1[1],9:G5}]   {(aSlot0.SequenceEqual(aSlot1) ? "identical: the model cannot tell first from second" : "different")}");
    aSlot0 = PerSlot(tokenizer.Encode("ab"), true).Data.AsSpan(0, 2).ToArray();
    aSlot1 = PerSlot(tokenizer.Encode("ba"), true).Data.AsSpan(2, 2).ToArray();
    Console.WriteLine($"  with    positions: 'a' in slot 0 → [{aSlot0[0],9:G5}, {aSlot0[1],9:G5}],  in slot 1 → [{aSlot1[0],9:G5}, {aSlot1[1],9:G5}]   {(aSlot0.SequenceEqual(aSlot1) ? "identical" : "different: the same letter is now a different input in each slot")}");
    Console.WriteLine();
    Console.WriteLine("Positions make every slot a different place. Attention (M5) is the mechanism that lets one slot look at another — which is when 'where' starts to matter.");
}
