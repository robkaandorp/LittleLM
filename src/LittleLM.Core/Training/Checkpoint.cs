using System.Buffers.Binary;

namespace LittleLM.Core;

/// <summary>
/// Saves and loads a trained model: the configuration followed by every parameter, as raw little-endian
/// floats. Nothing else — no optimiser state, no tokeniser (ours is rebuilt from the corpus in a
/// deterministic order, so the same corpus always gives the same IDs).
/// </summary>
/// <remarks>
/// <para>
/// The file is 4 bytes per number: the reference model of 826,433 parameters is a 3.3 MB file. The format
/// is deliberately this boring so that it can be read by anything that can read little-endian floats —
/// including a script that imports a checkpoint from another framework (M10).
/// </para>
/// <para>
/// Format: the ASCII magic <c>LTLM</c>, an int32 format version (1), the configuration (seven int32: vocab,
/// context, d_model, layers, heads, d_ff or −1 for "4 × d_model", and a float32 init std), an int32 count of
/// parameter tensors, then for each tensor an int32 length and that many float32.
/// </para>
/// </remarks>
public static class Checkpoint
{
    private static readonly byte[] Magic = "LTLM"u8.ToArray();
    private const int Version = 1;

    /// <summary>Writes <paramref name="model"/> to <paramref name="path"/> (overwriting).</summary>
    public static void Save(Gpt model, string path)
    {
        using var writer = new BinaryWriter(File.Create(path));
        writer.Write(Magic);
        writer.Write(Version);
        var c = model.Config;
        writer.Write(c.VocabSize);
        writer.Write(c.ContextLength);
        writer.Write(c.DModel);
        writer.Write(c.NLayers);
        writer.Write(c.NHeads);
        writer.Write(c.DFeedForward ?? -1);
        writer.Write(c.InitStd);
        var parameters = model.Parameters();
        writer.Write(parameters.Count);
        foreach (var p in parameters)
        {
            writer.Write(p.Length);
            foreach (var v in p.Data)
            {
                writer.Write(v);
            }
        }
    }

    /// <summary>
    /// Builds a model from the configuration in <paramref name="path"/> and copies the stored parameters into it.
    /// <paramref name="random"/> only seeds the initialisation that is overwritten immediately.
    /// </summary>
    public static Gpt Load(string path, Random random)
    {
        using var reader = new BinaryReader(File.OpenRead(path));
        if (!reader.ReadBytes(4).AsSpan().SequenceEqual(Magic))
        {
            throw new InvalidDataException($"{path} is not a LittleLM checkpoint (missing the LTLM magic).");
        }

        if (reader.ReadInt32() != Version)
        {
            throw new InvalidDataException($"{path} uses a checkpoint format this build cannot read.");
        }

        var vocab = reader.ReadInt32();
        var context = reader.ReadInt32();
        var dModel = reader.ReadInt32();
        var layers = reader.ReadInt32();
        var heads = reader.ReadInt32();
        var feedForward = reader.ReadInt32();
        var initStd = reader.ReadSingle();
        var config = new GptConfig(vocab, context, dModel, layers, heads, feedForward >= 0 ? feedForward : null, initStd);
        var model = new Gpt(config, random);
        var parameters = model.Parameters();
        if (reader.ReadInt32() != parameters.Count)
        {
            throw new InvalidDataException($"{path} was written for a different architecture.");
        }

        foreach (var p in parameters)
        {
            var length = reader.ReadInt32();
            if (length != p.Length)
            {
                throw new InvalidDataException($"{path}: expected {p.Length} values, found {length}.");
            }

            for (var i = 0; i < length; i++)
            {
                p.Data[i] = reader.ReadSingle();
            }
        }

        return model;
    }
}
