using System.Buffers.Binary;
using System.IO.Compression;

namespace LittleLM.Core;

/// <summary>
/// The model and character vocabulary recovered from a nanoGPT checkpoint.
/// </summary>
/// <param name="Model">A LittleLM model populated with the checkpoint's tensors.</param>
/// <param name="Tokenizer">The character vocabulary from <c>meta.pkl</c>, in nanoGPT ID order.</param>
/// <param name="SourceConfig">The raw nanoGPT <c>model_args</c> dictionary (layers, heads, width, context, vocabulary).</param>
/// <param name="TensorNames">Names of the tensors found in the checkpoint's model state.</param>
public sealed record NanoGptImport(Gpt Model, Tokenizer Tokenizer, IReadOnlyDictionary<object, object?> SourceConfig, IReadOnlyList<string> TensorNames);

/// <summary>
/// Imports a nanoGPT <c>ckpt.pt</c> and its <c>meta.pkl</c> into a little LittleLM model.
/// </summary>
/// <remarks>
/// <para>
/// <b>What a .pt file is.</b> Modern PyTorch writes a ZIP archive. <c>data.pkl</c> describes a
/// dictionary of tensors; the actual numbers live in <c>data/0</c>, <c>data/1</c>, … blobs. The
/// pickle reader here understands only that data-oriented subset; it never loads Python.
/// </para>
/// <para>
/// <b>The two layout differences that matter.</b> PyTorch's <c>nn.Linear</c> stores
/// <c>[out, in]</c> and computes <c>x·Wᵀ + b</c>; LittleLM stores <c>[in, out]</c> and computes
/// <c>x·W + b</c>, so every linear weight is transposed. nanoGPT also fuses q, k and v into
/// <c>c_attn.weight</c> (and the bias), so that tensor is split into three before transposition.
/// </para>
/// <para>
/// <b>Vocabulary.</b> The checkpoint has no tokenizer. <c>meta.pkl</c> is the character map written
/// by nanoGPT's <c>data/shakespeare_char/prepare.py</c>; its <c>itos</c> list is the ID order and
/// must have one entry per output logit. GPT-2 BPE checkpoints are not character models and are
/// rejected: their token IDs are not Unicode characters.
/// </para>
/// <para>
/// <b>Head tying.</b> nanoGPT ties <c>lm_head.weight</c> to the token embedding; LittleLM keeps a
/// separate output matrix. The importer copies the embedding (or an explicitly stored
/// <c>lm_head.weight</c>) into the head, so predictions match while the parameter count includes
/// the untied copy. The head bias does not exist in nanoGPT and stays zero.
/// </para>
/// </remarks>
public static class NanoGptCheckpoint
{
    /// <summary>
    /// Reads <paramref name="checkpointPath"/> and <paramref name="metaPath"/>. The model's
    /// parameters are filled with the checkpoint values; <paramref name="random"/> is only used to
    /// allocate the initial tensors that are immediately overwritten.
    /// </summary>
    public static NanoGptImport Load(
        string checkpointPath,
        string metaPath,
        Random random,
        NanoGptImportOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(checkpointPath);
        ArgumentNullException.ThrowIfNull(metaPath);
        ArgumentNullException.ThrowIfNull(random);
        options ??= new NanoGptImportOptions();

        var characters = ReadMeta(metaPath);
        using var archive = ZipFile.OpenRead(checkpointPath);
        var root = FindRoot(archive);
        var pickleEntry = FindEntry(archive, root, "data.pkl");
        byte[] pickle;
        using (var stream = pickleEntry.Open())
        using (var copy = new MemoryStream())
        {
            stream.CopyTo(copy);
            pickle = copy.ToArray();
        }

        var rootObject = PickleReader.Read(pickle);
        if (rootObject is not Dictionary<object, object?> rootDictionary)
        {
            throw new InvalidDataException($"{checkpointPath}: the pickle root is not a checkpoint dictionary.");
        }

        var state = FindState(rootDictionary)
            ?? throw new InvalidDataException($"{checkpointPath}: no model state dictionary was found.");
        var modelArgs = FindDictionary(rootDictionary, "model_args")
            ?? throw new InvalidDataException($"{checkpointPath}: no model_args dictionary was found; the architecture cannot be inferred.");

        var config = ConfigFrom(modelArgs, characters.Length, options);
        var tensors = new Dictionary<string, PickleTensor>(StringComparer.Ordinal);
        foreach (var (key, value) in state)
        {
            if (key is string name && value is PickleTensor tensor)
            {
                tensors[name] = tensor;
            }
        }

        if (tensors.Count == 0)
        {
            throw new InvalidDataException($"{checkpointPath}: the model state contains no tensors.");
        }

        var model = new Gpt(config, random);
        CopyEmbedding(model.Tokens.Table, "transformer.wte.weight", tensors, archive, root);
        CopyEmbedding(model.Positions.Table.Table, "transformer.wpe.weight", tensors, archive, root);
        CopyVector(model.FinalNorm.Gamma, "transformer.ln_f.weight", tensors, archive, root);
        if (config.Bias)
        {
            CopyVector(model.FinalNorm.Beta, "transformer.ln_f.bias", tensors, archive, root);
        }

        for (var layer = 0; layer < config.NLayers; layer++)
        {
            var block = model.Blocks[layer];
            CopyVector(block.Norm1.Gamma, $"transformer.h.{layer}.ln_1.weight", tensors, archive, root);
            CopyVector(block.Norm2.Gamma, $"transformer.h.{layer}.ln_2.weight", tensors, archive, root);
            if (config.Bias)
            {
                CopyVector(block.Norm1.Beta, $"transformer.h.{layer}.ln_1.bias", tensors, archive, root);
                CopyVector(block.Norm2.Beta, $"transformer.h.{layer}.ln_2.bias", tensors, archive, root);
            }

            CopyFusedQkv(block.Attention, $"transformer.h.{layer}.attn.c_attn", tensors, archive, root);
            CopyLinear(block.Attention.OutputProjection, $"transformer.h.{layer}.attn.c_proj", tensors, archive, root);
            CopyLinear(block.FeedForward.Hidden, $"transformer.h.{layer}.mlp.c_fc", tensors, archive, root);
            CopyLinear(block.FeedForward.Output, $"transformer.h.{layer}.mlp.c_proj", tensors, archive, root);
        }

        if (tensors.ContainsKey("lm_head.weight"))
        {
            CopyLinearWeight(model.Head.Weight, "lm_head.weight", tensors, archive, root);
        }
        else
        {
            CopyLinearWeight(model.Head.Weight, "transformer.wte.weight", tensors, archive, root);
        }

        Array.Clear(model.Head.Bias.Data);
        return new NanoGptImport(model, Tokenizer.FromCharacters(new string(characters)), modelArgs, tensors.Keys.OrderBy(k => k, StringComparer.Ordinal).ToArray());
    }

    private static GptConfig ConfigFrom(Dictionary<object, object?> args, int metaVocab, NanoGptImportOptions options)
    {
        var layers = Int(args, "n_layer") ?? 1;
        var heads = Int(args, "n_head") ?? 1;
        var width = Int(args, "n_embd") ?? 128;
        var context = Int(args, "block_size") ?? 1024;
        var vocab = Int(args, "vocab_size") ?? metaVocab;
        var bias = Bool(args, "bias") ?? true;
        if (vocab != metaVocab)
        {
            throw new InvalidDataException(
                $"The checkpoint has {vocab} logits but meta.pkl contains {metaVocab} symbols. The tokenizer and model must belong to the same checkpoint.");
        }

        if (options.FeedForward is { } feedForward && feedForward != 4 * width)
        {
            throw new NotSupportedException(
                $"nanoGPT's c_fc has 4 × d_model = {4 * width} rows; cannot import it into an MLP of width {feedForward}.");
        }

        if (options.VocabSize is { } expected && expected != metaVocab)
        {
            throw new InvalidDataException($"The checkpoint vocabulary has {metaVocab} symbols, not the expected {expected}.");
        }

        return new GptConfig(vocab, context, width, layers, heads, options.FeedForward, InitStd: 0.02f, Gelu: GeluKind.ExactErf, Bias: bias);
    }

    private static char[] ReadMeta(string path)
    {
        byte[] pickle;
        if (path.EndsWith(".pkl", StringComparison.OrdinalIgnoreCase))
        {
            pickle = File.ReadAllBytes(path);
        }
        else
        {
            throw new ArgumentException("The meta file should be nanoGPT's meta.pkl.", nameof(path));
        }

        var root = PickleReader.Read(pickle) as Dictionary<object, object?>
            ?? throw new InvalidDataException($"{path}: the pickle root is not a meta dictionary.");
        if (!root.TryGetValue("itos", out var itosValue))
        {
            throw new InvalidDataException($"{path}: no character vocabulary (itos) was found.");
        }

        var itos = ExtractCharacters(itosValue);
        if (itos is not char[] characters || characters.Length == 0)
        {
            throw new InvalidDataException($"{path}: no character vocabulary (itos) was found.");
        }

        if (characters.Distinct().Count() != characters.Length)
        {
            throw new InvalidDataException($"{path}: the itos vocabulary contains duplicate characters.");
        }

        return characters;
    }

    private static object? ExtractCharacters(object? value)
    {
        var list = value switch
        {
            List<object?> l => l,
            object?[] a => [.. a],
            Dictionary<object, object?> d => [.. d.OrderBy(p => Convert.ToInt32(p.Key, System.Globalization.CultureInfo.InvariantCulture)).Select(p => p.Value)],
            _ => null,
        };
        if (list is null)
        {
            return null;
        }

        var chars = new char[list.Count];
        for (var i = 0; i < list.Count; i++)
        {
            var s = list[i] as string;
            if (s is not { Length: 1 })
            {
                throw new NotSupportedException(
                    $"Vocabulary entry {i} is '{s ?? list[i]?.ToString()}', not one character. This importer handles nanoGPT's character-level metadata, not GPT-2 BPE.");
            }

            chars[i] = s[0];
        }

        return chars;
    }

    private static Dictionary<object, object?>? FindState(Dictionary<object, object?> root)
    {
        if (root.TryGetValue("state_dict", out var state) && state is Dictionary<object, object?> direct)
        {
            return direct;
        }

        if (root.TryGetValue("model", out state) && state is Dictionary<object, object?> model)
        {
            return model;
        }

        // A raw state_dict has tensor values directly at the top level.
        return root.Values.Any(v => v is PickleTensor) ? root : null;
    }

    private static Dictionary<object, object?>? FindDictionary(Dictionary<object, object?> root, string key) =>
        root.TryGetValue(key, out var value) && value is Dictionary<object, object?> dict ? dict : null;

    private static string FindRoot(ZipArchive archive)
    {
        var pkl = archive.Entries.FirstOrDefault(e => e.FullName.EndsWith("/data.pkl", StringComparison.Ordinal))
            ?? throw new InvalidDataException("The .pt archive has no data.pkl entry.");
        return pkl.FullName[..^"data.pkl".Length];
    }

    private static ZipArchiveEntry FindEntry(ZipArchive archive, string root, string relative) =>
        archive.GetEntry(root + relative)
        ?? archive.Entries.FirstOrDefault(e => e.FullName.EndsWith("/" + relative, StringComparison.Ordinal))
        ?? throw new InvalidDataException($"The .pt archive is missing {relative}.");

    private static int? Int(Dictionary<object, object?> values, string key) =>
        values.TryGetValue(key, out var value) && value is not null
            ? Convert.ToInt32(value, System.Globalization.CultureInfo.InvariantCulture)
            : null;

    private static bool? Bool(Dictionary<object, object?> values, string key) =>
        values.TryGetValue(key, out var value) ? value switch
        {
            bool b => b,
            int i => i != 0,
            _ => null,
        } : null;

    private static void CopyEmbedding(Tensor destination, string name, Dictionary<string, PickleTensor> tensors, ZipArchive archive, string root)
    {
        var (values, shape) = ReadTensor(name, tensors, archive, root);
        if (shape.Length != 2 || shape[0] != destination.Rows || shape[1] != destination.Cols)
        {
            throw new InvalidDataException($"{name}: shape [{string.Join(", ", shape)}] does not fit [{destination.Rows}, {destination.Cols}].");
        }

        values.CopyTo(destination.Data, 0);
    }

    private static void CopyVector(Tensor destination, string name, Dictionary<string, PickleTensor> tensors, ZipArchive archive, string root)
    {
        var (values, shape) = ReadTensor(name, tensors, archive, root);
        if (shape.Length != 1 || shape[0] != destination.Length)
        {
            throw new InvalidDataException($"{name}: shape [{string.Join(", ", shape)}] does not fit a vector of {destination.Length}.");
        }

        values.CopyTo(destination.Data, 0);
    }

    private static void CopyLinear(Linear linear, string name, Dictionary<string, PickleTensor> tensors, ZipArchive archive, string root)
    {
        CopyLinearWeight(linear.Weight, name + ".weight", tensors, archive, root);
        if (linear.HasBias)
        {
            CopyVector(linear.Bias, name + ".bias", tensors, archive, root);
        }
        else
        {
            Array.Clear(linear.Bias.Data);
        }
    }

    private static void CopyLinearWeight(Tensor destination, string name, Dictionary<string, PickleTensor> tensors, ZipArchive archive, string root)
    {
        var (values, shape) = ReadTensor(name, tensors, archive, root);
        if (shape.Length != 2)
        {
            throw new InvalidDataException($"{name}: expected a matrix, got rank {shape.Length}.");
        }

        // PyTorch Linear weight is [out, in]; LittleLM's is [in, out]. The checkpoint may also
        // store a transposed view, so ReadTensor always gives row-major [out, in] values.
        if (shape[0] != destination.Cols || shape[1] != destination.Rows)
        {
            throw new InvalidDataException(
                $"{name}: shape [{shape[0]}, {shape[1]}] cannot be transposed into [{destination.Rows}, {destination.Cols}].");
        }

        for (var output = 0; output < shape[0]; output++)
        {
            for (var input = 0; input < shape[1]; input++)
            {
                destination.Data[input * destination.Cols + output] = values[output * shape[1] + input];
            }
        }
    }

    private static void CopyFusedQkv(MultiHeadAttention attention, string name, Dictionary<string, PickleTensor> tensors, ZipArchive archive, string root)
    {
        var (weight, shape) = ReadTensor(name + ".weight", tensors, archive, root);
        var d = attention.DModel;
        if (shape.Length != 2 || shape[0] != 3 * d || shape[1] != d)
        {
            throw new InvalidDataException($"{name}.weight: shape [{string.Join(", ", shape)}] is not the fused [3·{d}, {d}] QKV matrix.");
        }

        var hasBias = attention.QueryProjection.HasBias;
        var bias = new float[3 * d];
        if (hasBias)
        {
            var (biasValues, biasShape) = ReadTensor(name + ".bias", tensors, archive, root);
            if (biasShape.Length != 1 || biasShape[0] != 3 * d)
            {
                throw new InvalidDataException($"{name}.bias: shape [{string.Join(", ", biasShape)}] is not the fused [3·{d}] QKV bias.");
            }

            bias = biasValues;
        }

        SplitQkv(attention.QueryProjection, weight, bias, 0, d);
        SplitQkv(attention.KeyProjection, weight, bias, d, d);
        SplitQkv(attention.ValueProjection, weight, bias, 2 * d, d);
    }

    private static void SplitQkv(Linear linear, float[] fusedWeight, float[] fusedBias, int rowOffset, int d)
    {
        for (var output = 0; output < d; output++)
        {
            linear.Bias.Data[output] = fusedBias[rowOffset + output];
            for (var input = 0; input < d; input++)
            {
                // [3d, d] fused, row-major; transposing one [d, d] slice into [d, d] LittleLM.
                linear.Weight.Data[input * d + output] = fusedWeight[(rowOffset + output) * d + input];
            }
        }
    }

    private static (float[] Values, long[] Shape) ReadTensor(
        string name,
        Dictionary<string, PickleTensor> tensors,
        ZipArchive archive,
        string root)
    {
        if (!tensors.TryGetValue(name, out var tensor))
        {
            throw new InvalidDataException($"The checkpoint is missing required tensor '{name}'.");
        }

        if (tensor.Storage.Count < 0)
        {
            throw new InvalidDataException($"{name}: storage '{tensor.Storage.Key}' has a negative length.");
        }

        var entry = FindEntry(archive, root, "data/" + tensor.Storage.Key);
        using var stream = entry.Open();
        using var copy = new MemoryStream();
        stream.CopyTo(copy);
        var bytes = copy.ToArray();

        var kind = tensor.Storage.Kind;
        var elementSize = StorageElementSize(kind);
        if (tensor.Storage.Count > long.MaxValue / elementSize)
        {
            throw new InvalidDataException($"{name}: storage is too large.");
        }

        var requiredBytes = tensor.Storage.Count * elementSize;
        if (bytes.LongLength < requiredBytes)
        {
            throw new InvalidDataException(
                $"{name}: storage '{tensor.Storage.Key}' has {bytes.Length} bytes, but {requiredBytes} are needed.");
        }

        var storage = new float[tensor.Storage.Count];
        for (var i = 0; i < storage.Length; i++)
        {
            storage[i] = ReadElement(kind, bytes, i);
        }

        var length = 1L;
        foreach (var dimension in tensor.Shape)
        {
            if (dimension < 0)
            {
                throw new InvalidDataException($"{name}: negative shape dimension {dimension}.");
            }

            length = checked(length * dimension);
        }

        if (length != tensor.Storage.Count)
        {
            throw new InvalidDataException(
                $"{name}: shape [{string.Join(", ", tensor.Shape)}] has {length} values but the storage has {tensor.Storage.Count}. " +
                "Non-contiguous views are not supported by this importer.");
        }

        // Validate the stride describes a contiguous row-major tensor. nanoGPT saves contiguous
        // parameters; if a checkpoint was view-mangled, silently using the wrong order would corrupt
        // the model, so reject it instead.
        var expected = 1L;
        for (var axis = tensor.Shape.Count - 1; axis >= 0; axis--)
        {
            if (tensor.Stride[axis] != expected)
            {
                throw new NotSupportedException(
                    $"{name}: non-contiguous stride [{string.Join(", ", tensor.Stride)}] is not supported; resave the checkpoint with contiguous tensors.");
            }

            expected = checked(expected * tensor.Shape[axis]);
        }

        if (tensor.Offset != 0)
        {
            throw new NotSupportedException($"{name}: a storage offset of {tensor.Offset} is not supported.");
        }

        return (storage, tensor.Shape.ToArray());
    }

    private static int StorageElementSize(string kind) => kind switch
    {
        "FloatStorage" or "TypedStorage" => 4,
        "DoubleStorage" => 8,
        "HalfStorage" => 2,
        "BFloat16Storage" => 2,
        "LongStorage" => 8,
        "IntStorage" => 4,
        "ShortStorage" => 2,
        "CharStorage" or "ByteStorage" => 1,
        "BoolStorage" => 1,
        _ => throw new NotSupportedException($"Unsupported PyTorch storage type '{kind}'."),
    };

    private static float ReadElement(string kind, byte[] bytes, long index)
    {
        var offset = checked((int)(index * StorageElementSize(kind)));
        return kind switch
        {
            "FloatStorage" or "TypedStorage" => BinaryPrimitives.ReadSingleLittleEndian(bytes.AsSpan(offset, 4)),
            "DoubleStorage" => (float)BinaryPrimitives.ReadDoubleLittleEndian(bytes.AsSpan(offset, 8)),
            "HalfStorage" => (float)BinaryPrimitives.ReadHalfLittleEndian(bytes.AsSpan(offset, 2)),
            "BFloat16Storage" => ReadBFloat16(bytes.AsSpan(offset, 2)),
            "LongStorage" => BinaryPrimitives.ReadInt64LittleEndian(bytes.AsSpan(offset, 8)),
            "IntStorage" => BinaryPrimitives.ReadInt32LittleEndian(bytes.AsSpan(offset, 4)),
            "ShortStorage" => BinaryPrimitives.ReadInt16LittleEndian(bytes.AsSpan(offset, 2)),
            "CharStorage" => unchecked((sbyte)bytes[offset]),
            "ByteStorage" => bytes[offset],
            "BoolStorage" => bytes[offset] == 0 ? 0f : 1f,
            _ => throw new NotSupportedException($"Unsupported PyTorch storage type '{kind}'."),
        };
    }

    private static float ReadBFloat16(ReadOnlySpan<byte> bytes)
    {
        // bfloat16 is the high 16 bits of an IEEE float32. The low bits are not stored; decoding is
        // exact, and the precision loss happened when the checkpoint was saved.
        var bits = (uint)(bytes[0] | (bytes[1] << 8)) << 16;
        return BitConverter.Int32BitsToSingle(unchecked((int)bits));
    }
}

/// <summary>
/// Optional overrides for a nanoGPT import. Defaults follow the checkpoint's <c>model_args</c>.
/// </summary>
/// <param name="FeedForward">
/// LittleLM's MLP hidden width. Null uses the architecture's standard <c>4 × d_model</c>, matching
/// nanoGPT's <c>c_fc</c>. A different value would make the imported <c>c_fc</c> shape invalid.
/// </param>
/// <param name="VocabSize">If set, require <c>meta.pkl</c> to contain exactly this many symbols.</param>
public sealed record NanoGptImportOptions(int? FeedForward = null, int? VocabSize = null);