#:project ../src/LittleLM.Core/LittleLM.Core.csproj

// Milestone 10 experiment: `dotnet run experiments/import-nanogpt.cs [ckpt.pt] [meta.pkl]`
//
// Reads a nanoGPT character-level checkpoint with no Python and no ML library, prints its recovered
// configuration and vocabulary, compares the imported model's next-token distribution with the
// LittleLM checkpoint it is saved to, and generates a short greedy continuation.
//
// Default paths are the development fixture under /tmp/nanogpt. Any nanoGPT character checkpoint
// and its meta.pkl work. GPT-2 BPE checkpoints are deliberately rejected: their vocabulary is not
// characters.

using LittleLM.Core;

var ckpt = args.Length > 0 ? args[0] : "/tmp/nanogpt/ckpt.pt";
var meta = args.Length > 1 ? args[1] : "/tmp/nanogpt/meta.pkl";
if (!File.Exists(ckpt) || !File.Exists(meta))
{
    Console.WriteLine($"Need {ckpt} and {meta}.");
    Console.WriteLine("Train nanoGPT's Shakespeare character model, then pass its ckpt.pt and meta.pkl.");
    return;
}

var imported = NanoGptCheckpoint.Load(ckpt, meta, new Random(0));
var model = imported.Model;
var tokenizer = imported.Tokenizer;
Console.WriteLine($"imported {model.ParameterCount():N0} parameters: {model.Config}");
Console.WriteLine($"vocabulary ({tokenizer.VocabSize} IDs in meta.pkl order): \"{new string(tokenizer.Characters).Replace("\n", "\\n")}\"");
Console.WriteLine($"tensors ({imported.TensorNames.Count}): {string.Join(", ", imported.TensorNames.Take(6))}, …");
Console.WriteLine();

const string prompt = "ROMEO:";
var ids = tokenizer.Encode(prompt);
using (GradMode.NoGrad())
{
    var logits = model.Forward(ids, 1);
    var last = logits.Data.AsSpan(logits.Data.Length - tokenizer.VocabSize).ToArray();
    var top = Enumerable.Range(0, tokenizer.VocabSize).OrderByDescending(i => last[i]).Take(8);
    Console.WriteLine($"top predictions after \"{prompt}\": " +
        string.Join(" | ", top.Select(i => $"'{Show(tokenizer.CharOf(i))}' {last[i]:F2}")));
}

var output = Path.Combine(Path.GetTempPath(), "littlelm-nanogpt.lm");
Checkpoint.Save(model, tokenizer, output);
var reloaded = Checkpoint.Load(output, new Random(1));
var before = model.Forward(ids, 1);
var after = reloaded.Model.Forward(ids, 1);
var same = before.Data.AsSpan().SequenceEqual(after.Data);
Console.WriteLine($"save/load round trip preserves all logits: {same} ({new FileInfo(output).Length / 1024f / 1024f:F1} MB)");
Console.WriteLine();
Console.WriteLine("greedy continuation:");
Console.WriteLine(Generator.Generate(model, tokenizer, prompt, 160, new Random(1), SamplingOptions.Greedy));

static string Show(char c) => c == '\n' ? "\\n" : c == ' ' ? "␣" : c.ToString();