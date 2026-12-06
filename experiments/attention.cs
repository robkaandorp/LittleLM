#:project ../src/LittleLM.Core/LittleLM.Core.csproj

// Milestone 5 experiment: `dotnet run experiments/attention.cs`
//
//   1. what the causal mask does — attention weights of an untrained model: the upper triangle is 0;
//   2. why scores are divided by √d_head;
//   3. a 1-layer, 1-head model trained to copy the previous token — and the attention
//      matrix it learns: a stripe one below the diagonal.
//
// Needs data/tiny-shakespeare.txt (see the README for the download command).

using System.Diagnostics;
using System.Text;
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
var vocab = tokenizer.VocabSize;
var data = tokenizer.Encode(corpus);

const int dim = 16;
const int context = 12;
const string line = "O Romeo, Romeo! wherefore art thou Romeo?";
var ids = tokenizer.Encode(line)[..context];
var chars = tokenizer.Decode(ids);

// ---- 1. The causal mask: attention weights before training ----------------------------------------

Console.WriteLine("1. Attention weights of an UNTRAINED 4-head attention layer (random weights)");
Console.WriteLine();
var untrained = new MultiHeadAttention(dim, 4, new Random(5));
using (GradMode.NoGrad())
{
    var x = new Embedding(vocab, dim, new Random(6), std: 0.5f).Forward(ids, 1, context)
          + new PositionalEmbedding(context, dim, new Random(7), std: 0.5f).Forward(context, 1);
    var weights = untrained.ForwardWithWeights(x).AttentionWeights;   // [1, 4, T, T]
    for (var h = 0; h < 4; h++)
    {
        Console.WriteLine($"   head {h}");
        PrintWeights(weights, chars, h);
    }
}
Console.WriteLine("   Random weights, so the pattern is noise — but every row puts 0 on the positions after it (the dots");
Console.WriteLine("   above the diagonal). Nothing has been learned yet; the zeros are the causal mask.");
Console.WriteLine();

// ---- 2. Why divide by √d ---------------------------------------------------------------------------

Console.WriteLine("2. Why divide the scores by √d_head: the largest weight in a row for random ±1 vectors");
Console.WriteLine();
var sw = Stopwatch.StartNew();
var rand = new Random(1);
foreach (var d in new[] { 4, 16, 64, 256 })
{
    var q = Tensor.Random([8, d], rand);
    var k = Tensor.Random([8, d], rand);
    var raw = TensorMath.Softmax(TensorMath.MatMul(q, TensorMath.Transpose(k)));
    var scaled = TensorMath.Softmax(TensorMath.MatMul(q, TensorMath.Transpose(k)) * (1f / MathF.Sqrt(d)));
    Console.WriteLine($"   d_head = {d,3}:  unscaled {raw.Max(1).Max()[0]:F2}   scaled {scaled.Max(1).Max()[0]:F2}");
}
Console.WriteLine("   Unscaled, the scores spread out as √d and the softmax collapses towards 'look at one thing only'");
Console.WriteLine("   — and a saturated softmax has (almost) no gradient left to learn *which* position to look at.");
Console.WriteLine();

// ---- 3. Learning to copy the previous token ---------------------------------------------------------

Console.WriteLine($"3. A 1-layer, 1-head model trained to copy the previous token: {dim}-wide, context {context}, {vocab} symbols");
Console.WriteLine();
var rng = new Random(5);
var embedding = new Embedding(vocab, dim, rng, std: 0.5f);
var positions = new PositionalEmbedding(context, dim, rng, std: 0.5f);
var attention = new MultiHeadAttention(dim, 1, rng);
var head = new Linear(dim, vocab, rng);
List<Tensor> parameters = [.. embedding.Parameters(), .. positions.Parameters(), .. attention.Parameters(), .. head.Parameters()];
var optimiser = new Sgd(parameters, 0.1f);

Tensor Forward(int[] ids, int batch)
{
    var x = embedding.Forward(ids, batch, context) + positions.Forward(context, batch);
    return head.Forward(attention.Forward(x));
}

// Only positions 1 … T−1 have a previous token to copy. A selection matrix picks their rows out of the
// flattened logits: row (b, t−1) of the selection has its 1 in column b·T + t.
(float loss, float accuracy) Step(int batch, bool train)
{
    var sequenceIds = new int[batch * context];
    var targets = new int[batch * (context - 1)];
    for (var b = 0; b < batch; b++)
    {
        var start = rng.Next(data.Length - context - 1);
        for (var t = 0; t < context; t++)
        {
            sequenceIds[b * context + t] = data[start + t];
            if (t >= 1)
            {
                targets[b * (context - 1) + t - 1] = data[start + t - 1];
            }
        }
    }

    var logits = Forward(sequenceIds, batch).Reshape(batch * context, vocab);
    var selection = new Tensor(batch * (context - 1), batch * context);
    for (var b = 0; b < batch; b++)
    {
        for (var t = 1; t < context; t++)
        {
            selection[b * (context - 1) + t - 1, b * context + t] = 1f;
        }
    }

    var picked = TensorMath.MatMul(selection, logits);
    var loss = Functions.CrossEntropyLoss(picked, targets);
    var correct = 0;
    for (var r = 0; r < targets.Length; r++)
    {
        var best = 0;
        for (var c = 1; c < vocab; c++)
        {
            if (picked[r, c] > picked[r, best])
            {
                best = c;
            }
        }

        if (best == targets[r])
        {
            correct++;
        }
    }

    if (train)
    {
        foreach (var p in parameters)
        {
            p.ZeroGrad();
        }

        loss.Backward();
        optimiser.Step();
    }

    return (loss[0], (float)correct / targets.Length);
}

const int steps = 1500;
for (var i = 1; i <= steps; i++)
{
    var (loss, acc) = Step(16, true);
    if (i == 1 || i % 250 == 0)
    {
        var (valLoss, valAcc) = Step(64, false);
        Console.WriteLine($"   step {i,5}  train loss {loss:F3}  acc {acc:P0}   |   held-out loss {valLoss:F3}  acc {valAcc:P0}   ({sw.ElapsedMilliseconds} ms)");
    }
}

Console.WriteLine();
Console.WriteLine($"   Attention weights of the trained head for \"{chars}\" (rows = query position, columns = key position):");
using (GradMode.NoGrad())
{
    var x = embedding.Forward(ids, 1, context) + positions.Forward(context, 1);
    var weights = attention.ForwardWithWeights(x).AttentionWeights;
    PrintWeights(weights, chars, 0);
}
Console.WriteLine("   The stripe just below the diagonal: every position looks at the one before it — the previous token.");
Console.WriteLine("   Row 0 has nothing before it and looks at itself; nobody looks at the future.");
Console.WriteLine();

// ---- 4. The same two pictures as an SVG heat-map, for people who learn by looking ----------------------

// Written next to this repository's docs. Colour = attention weight: white 0 → dark blue 1.
var diagrams = Path.GetFullPath(Path.Combine(Path.GetDirectoryName(path)!, "..", "docs", "diagrams"));
Directory.CreateDirectory(diagrams);
var svgPath = Path.Combine(diagrams, "attention-learned.svg");
File.WriteAllText(svgPath, BuildHeatmapSvg(untrained, embedding, positions, attention, ids, chars));
Console.WriteLine($"4. Heat-map written to {svgPath}");
Console.WriteLine("   Left: the four untrained heads (noise, except for the zeros above the diagonal). Right: the trained copy head.");
Console.WriteLine();

static string BuildHeatmapSvg(MultiHeadAttention untrained, Embedding embedding, PositionalEmbedding positions, MultiHeadAttention trained, int[] ids, string chars)
{
    var sb = new System.Text.StringBuilder();
    sb.AppendLine("<?xml version=\"1.0\" encoding=\"utf-8\"?>");
    sb.AppendLine("<!-- Generated by experiments/attention.cs (deterministic: fixed seeds). Attention weights as a heat-map. -->");
    sb.AppendLine("<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 1200 560\" width=\"1200\" height=\"560\" font-family=\"Segoe UI, Helvetica, Arial, sans-serif\">");
    sb.AppendLine("  <style>.t{font-size:20px;font-weight:600;fill:#102027}.h{font-size:14px;font-weight:600;fill:#263238}.s{font-size:11px;fill:#546e7a}.l{font-size:11px;fill:#37474f;text-anchor:middle;font-family:Consolas,Menlo,monospace}</style>");
    sb.AppendLine("  <rect width=\"1200\" height=\"560\" fill=\"#ffffff\"/>");
    sb.AppendLine("  <text x=\"40\" y=\"40\" class=\"t\">Attention weights as heat-maps — white is 0, dark blue is all of the weight</text>");
    sb.AppendLine("  <text x=\"40\" y=\"62\" class=\"s\">Rows are query positions (who is looking), columns are key positions (who is looked at). Each row sums to 1. Generated by experiments/attention.cs.</text>");

    // Left: the four untrained heads.
    sb.AppendLine("  <text x=\"40\" y=\"78\" class=\"h\">Untrained, 4 heads: random weights, so the pattern is noise — except the zeros above the diagonal (the causal mask).</text>");
    Tensor untrainedWeights;
    using (GradMode.NoGrad())
    {
        var x = embedding.Forward(ids, 1, chars.Length) + positions.Forward(chars.Length, 1);
        untrainedWeights = untrained.ForwardWithWeights(x).AttentionWeights;   // [1, 4, T, T]
    }

    for (var h = 0; h < 4; h++)
    {
        var ox = 60 + (h % 2) * 230;
        var oy = 120 + (h / 2) * 200;
        sb.AppendLine($"  <text x=\"{ox}\" y=\"{oy - 8}\" class=\"s\">head {h}</text>");
        AppendHeatmap(sb, untrainedWeights, h, chars, ox, oy, 13, withLabels: false);
    }

    // Right: the trained copy head.
    sb.AppendLine("  <text x=\"600\" y=\"96\" class=\"h\">Trained to copy the previous token (1 head): a stripe one below the diagonal.</text>");
    Tensor trainedWeights;
    using (GradMode.NoGrad())
    {
        var x = embedding.Forward(ids, 1, chars.Length) + positions.Forward(chars.Length, 1);
        trainedWeights = trained.ForwardWithWeights(x).AttentionWeights;   // [1, 1, T, T]
    }

    AppendHeatmap(sb, trainedWeights, 0, chars, 600, 130, 28, withLabels: true);
    sb.AppendLine("  <text x=\"600\" y=\"500\" class=\"s\">Every position looks at the one before it. Row 0 has nothing before it and looks at itself. Nobody looks at the future.</text>");
    sb.AppendLine("  <text x=\"600\" y=\"516\" class=\"s\">The model was never told to do this: it is the pattern that reduced the loss when the previous token was the answer.</text>");

    // Legend.
    sb.AppendLine("  <defs><linearGradient id=\"g\" x1=\"0\" y1=\"1\" x2=\"0\" y2=\"0\"><stop offset=\"0\" stop-color=\"#ffffff\"/><stop offset=\"1\" stop-color=\"#1a237e\"/></linearGradient></defs>");
    sb.AppendLine("  <rect x=\"990\" y=\"130\" width=\"24\" height=\"180\" fill=\"url(#g)\" stroke=\"#90a4ae\"/>");
    sb.AppendLine("  <text x=\"1024\" y=\"314\" class=\"s\">0</text>");
    sb.AppendLine("  <text x=\"1024\" y=\"136\" class=\"s\">1 (all the weight)</text>");
    sb.AppendLine("</svg>");
    return sb.ToString();
}

static void AppendHeatmap(StringBuilder sb, Tensor weights, int head, string chars, int ox, int oy, int cell, bool withLabels)
{
    var n = chars.Length;
    for (var i = 0; i < n; i++)
    {
        for (var j = 0; j < n; j++)
        {
            var w = weights[0, head, i, j];
            var r = (int)MathF.Round(255f - (255f - 26f) * w);
            var g = (int)MathF.Round(255f - (255f - 35f) * w);
            var b = (int)MathF.Round(255f - (255f - 126f) * w);
            var text = w < 0.005f || cell < 20 ? "" : (w >= 0.995f ? "100" : MathF.Round(w * 100).ToString("0"));
            sb.Append($"  <rect x=\"{ox + j * cell}\" y=\"{oy + i * cell}\" width=\"{cell}\" height=\"{cell}\" fill=\"rgb({r},{g},{b})\" stroke=\"#b0bec5\" stroke-width=\"0.5\"/>");
            if (text.Length > 0)
            {
                var colour = w > 0.5f ? "#ffffff" : "#263238";
                sb.Append($"<text x=\"{ox + j * cell + cell / 2}\" y=\"{oy + i * cell + cell / 2 + 4}\" class=\"l\" fill=\"{colour}\">{text}</text>");
            }

            sb.AppendLine();
        }
    }

    if (withLabels)
    {
        for (var i = 0; i < n; i++)
        {
            sb.AppendLine($"  <text x=\"{ox - 8}\" y=\"{oy + i * cell + cell / 2 + 4}\" class=\"l\" text-anchor=\"end\">{Label(chars[i])}</text>");
            sb.AppendLine($"  <text x=\"{ox + i * cell + cell / 2}\" y=\"{oy - 6}\" class=\"l\">{Label(chars[i])}</text>");
        }
    }
}

static string Label(char c) => c == ' ' ? "␣" : System.Security.SecurityElement.Escape(c.ToString())!;

static void PrintWeights(Tensor w, string text, int head)
{
    var n = w.Cols;
    Console.Write("         ");
    for (var j = 0; j < n; j++)
    {
        Console.Write($"{j,4}");
    }

    Console.WriteLine();
    for (var i = 0; i < n; i++)
    {
        Console.Write($"   {i,3} '{text[i]}' ");
        for (var j = 0; j < n; j++)
        {
            var v = w[0, head, i, j];
            Console.Write(v < 0.005f ? "   ." : $"{MathF.Round(v * 100),4:0}");
        }

        Console.WriteLine();
    }
}
