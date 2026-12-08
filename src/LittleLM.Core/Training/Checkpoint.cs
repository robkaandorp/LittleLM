using System.Buffers.Binary;

namespace LittleLM.Core;

/// <summary>A model loaded from a checkpoint, with the tokenizer it was trained with.</summary>
public sealed record LoadedModel(Gpt Model, Tokenizer Tokenizer);

/// <summary>
/// Saves and loads a trained model: the configuration, its vocabulary and every parameter, as raw
/// little-endian values. Nothing else — no optimiser state (resuming a run mid-schedule is not a goal).
/// </summary>
/// <remarks>
/// <para>
/// The file is 4 bytes per number: the reference model of 826,433 parameters is a 3.3 MB file. The format
/// is deliberately this boring so that it can be read by anything that can read little-endian floats —
/// including a script that imports a checkpoint from another framework (M10).
/// </para>
/// <para>
/// Format (version 3): the ASCII magic <c>LTLM</c>, an int32 format version, the configuration (six int32:
/// vocab, context, d_model, layers, heads, d_ff or −1 for "4 × d_model", then a float32 init std), an int32
/// <see cref="GeluKind"/> and a bool bias flag, the vocabulary (an int32 count and that many UTF-16 code
/// units, in ID order), an int32 count of parameter tensors, then for each tensor an int32 length and that
/// many float32. The vocabulary is 134 bytes for Shakespeare and the v3 header adds five bytes to v2's.
/// </para>
/// <para>
/// Version 1 (M7) stored no vocabulary and relied on rebuilding it from the corpus. Generation (M8) must
/// decode without the corpus, so the characters travel with the weights (D-038); a version-1 file is refused
/// with a message saying so. Version 2 has no activation/bias fields: it is read with the tanh GELU and biases
/// every pre-M10 model was trained with (D-052).
/// </para>
/// </remarks>
public static class Checkpoint
{
    private static readonly byte[] Magic = "LTLM"u8.ToArray();
    private const int Version = 3;

    /// <summary>Writes <paramref name="model"/> and the <paramref name="tokenizer"/> it was trained with to
    /// <paramref name="path"/> (overwriting).</summary>
    public static void Save(Gpt model, Tokenizer tokenizer, string path)
    {
        if (tokenizer.VocabSize != model.Config.VocabSize)
        {
            throw new ArgumentException($"The tokenizer has {tokenizer.VocabSize} symbols, the model a vocabulary of {model.Config.VocabSize}.");
        }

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
        writer.Write((int)c.Gelu);
        writer.Write(c.Bias);
        writer.Write(tokenizer.VocabSize);
        foreach (var ch in tokenizer.Characters)
        {
            writer.Write((ushort)ch);   // two bytes per code unit, whatever the character
        }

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
    /// Builds a model from the configuration in <paramref name="path"/> and copies the stored parameters into it,
    /// together with the tokenizer it was trained with. <paramref name="random"/> only seeds the
    /// initialisation that is overwritten immediately.
    /// </summary>
    public static LoadedModel Load(string path, Random random)
    {
        using var reader = new BinaryReader(File.OpenRead(path));
        if (!reader.ReadBytes(4).AsSpan().SequenceEqual(Magic))
        {
            throw new InvalidDataException($"{path} is not a LittleLM checkpoint (missing the LTLM magic).");
        }

        var version = reader.ReadInt32();
        if (version is not (2 or 3))
        {
            throw new InvalidDataException(version == 1
                ? $"{path} was written by milestone 7, before checkpoints carried a vocabulary; train the model again to sample from it."
                : $"{path} uses checkpoint format version {version}, which this build cannot read.");
        }

        var vocab = reader.ReadInt32();
        var context = reader.ReadInt32();
        var dModel = reader.ReadInt32();
        var layers = reader.ReadInt32();
        var heads = reader.ReadInt32();
        var feedForward = reader.ReadInt32();
        var initStd = reader.ReadSingle();
        var gelu = version >= 3 ? (GeluKind)reader.ReadInt32() : GeluKind.TanhApproximate;
        var bias = version < 3 || reader.ReadBoolean();
        var count = reader.ReadInt32();
        var characters = new char[count];
        for (var i = 0; i < count; i++)
        {
            characters[i] = (char)reader.ReadUInt16();
        }
        if (characters.Length != vocab)
        {
            throw new InvalidDataException($"{path}: the vocabulary of {characters.Length} symbols does not match a model with {vocab}.");
        }

        var config = new GptConfig(vocab, context, dModel, layers, heads, feedForward >= 0 ? feedForward : null, initStd, gelu, bias);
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

        return new LoadedModel(model, Tokenizer.FromCharacters(new string(characters)));
    }
}
