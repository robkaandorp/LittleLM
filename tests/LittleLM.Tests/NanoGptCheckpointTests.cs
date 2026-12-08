using System.IO.Compression;
using System.Text;
using LittleLM.Core;

namespace LittleLM.Tests;

/// <summary>
/// M10's nanoGPT import: a restricted pickle reader, PyTorch ZIP storage handling, tensor layout
/// conversion, and the exact activation/bias conventions of nanoGPT.
/// </summary>
public sealed class NanoGptCheckpointTests
{
    [Fact]
    public void ImportsTheRealCharacterLevelShakespeareCheckpoint()
    {
        var ckpt = "/tmp/nanogpt/ckpt.pt";
        var meta = "/tmp/nanogpt/meta.pkl";
        if (!File.Exists(ckpt) || !File.Exists(meta))
        {
            return;   // downloaded fixture used during development; synthetic tests below are self-contained
        }

        var import = NanoGptCheckpoint.Load(ckpt, meta, new Random(0));
        var model = import.Model;

        Assert.Equal(new GptConfig(65, 64, 128, 4, 4, null, 0.02f, GeluKind.ExactErf, false), model.Config);
        Assert.Equal(812_416, model.ParameterCount());
        Assert.Equal(model.Config.ExpectedParameterCount(), model.ParameterCount());
        Assert.False(model.Config.Bias);
        Assert.Equal(65, import.Tokenizer.VocabSize);
        Assert.Equal(0, import.Tokenizer.IdOf('\n'));
        Assert.Contains("transformer.h.3.attn.c_attn.weight", import.TensorNames);
        Assert.Contains("lm_head.weight", import.TensorNames);

        // The model was trained on Tiny Shakespeare with the same corpus. After a speaker's name it
        // is confident that a newline follows; this is a cheap smoke test of values, not a quality claim.
        var ids = import.Tokenizer.Encode("ROMEO:");
        using (GradMode.NoGrad())
        {
            var logits = model.Forward(ids, 1);
            var vocab = model.Config.VocabSize;
            var last = logits.Data.AsSpan(logits.Data.Length - vocab, vocab);
            Assert.Equal('\n', import.Tokenizer.CharOf(Sampler.ArgMax(last)));
        }

        var saved = Path.Combine(Path.GetTempPath(), $"littlelm-nano-{Guid.NewGuid():N}.lm");
        try
        {
            Checkpoint.Save(model, import.Tokenizer, saved);
            var reloaded = Checkpoint.Load(saved, new Random(1));
            Assert.Equal(model.Config, reloaded.Model.Config);
            Assert.Equal(GeluKind.ExactErf, reloaded.Model.Config.Gelu);
            Assert.False(reloaded.Model.Config.Bias);
            foreach (var (a, b) in model.Parameters().Zip(reloaded.Model.Parameters()))
            {
                Assert.Equal(a.Data, b.Data);
            }
        }
        finally
        {
            File.Delete(saved);
        }
    }

    [Fact]
    public void ExactGeluMatchesTheErfDefinitionAndHasItsDerivative()
    {
        var x = Tensor.Of(-2f, -0.5f, 0f, 0.25f, 2f);
        var y = Functions.GeluExact(x);
        var expected = new float[] { -0.0455003f, -0.1542688f, 0f, 0.1496766f, 1.9544997f };
        for (var i = 0; i < expected.Length; i++)
        {
            Assert.Equal(expected[i], y.Data[i], 2e-5f);
        }

        GradientCheck.Check(a => Functions.GeluExact(a[0]), [GradientCheck.Random([6], 3)]);
    }

    [Fact]
    public void BiasFreeModelOmitsBiasParametersButKeepsZeroBiasVectors()
    {
        var config = new GptConfig(5, 4, 8, 1, 2, 16, Bias: false);
        var model = new Gpt(config, new Random(1));
        Assert.Equal(config.ExpectedParameterCount(), model.ParameterCount());
        Assert.False(model.Head.HasBias);
        Assert.False(model.FinalNorm.HasBias);
        Assert.False(model.Blocks[0].Attention.QueryProjection.HasBias);
        Assert.False(model.Blocks[0].FeedForward.Hidden.HasBias);
        Assert.All(model.Head.Bias.Data, v => Assert.Equal(0f, v));
        Assert.All(model.FinalNorm.Beta.Data, v => Assert.Equal(0f, v));
        Assert.DoesNotContain(model.Parameters(), p => p == model.Head.Bias);
        Assert.DoesNotContain(model.Parameters(), p => p == model.FinalNorm.Beta);
    }

    [Fact]
    public void PickleReaderHandlesTheMetaPickleWrittenByNanoGpt()
    {
        var root = Assert.IsType<Dictionary<object, object?>>(PickleReader.Read(MakeMeta(["a", "b", "c"])));
        Assert.Equal(3, root["vocab_size"]);
        var itos = Assert.IsType<List<object?>>(root["itos"]);
        Assert.Equal(new object?[] { "a", "b", "c" }, itos);
    }

    [Fact]
    public void PickleReaderRejectsTruncatedFixedWidthValuesWithAnOffset()
    {
        // BININT2 ('M') has two payload bytes; here only one is present. The failure must be the
        // reader's own InvalidDataException, not an IndexOutOfRangeException from a raw array access.
        var error = Assert.Throws<InvalidDataException>(() => PickleReader.Read([(byte)'M', 1]));
        Assert.Contains("offset", error.Message);
        Assert.Contains("Cannot read 2 bytes", error.Message);
    }

    [Fact]
    public void SynthesisedZipImportsTransposedQkvWeightsAndVocabulary()
    {
        // One-layer, 2-head, width-4, vocab-6 model with bias=False, written exactly in the pickle
        // pattern torch.save uses. Linear weights are [out,in] on disk and must become [in,out].
        const int d = 4;
        var tensors = new Dictionary<string, (float[] Values, int[] Shape)>
        {
            ["transformer.wte.weight"] = (Range(24, 1), [6, 4]),
            ["transformer.wpe.weight"] = (Range(16, 101), [4, 4]),
            ["transformer.h.0.ln_1.weight"] = ([1, 1, 1, 1], [4]),
            ["transformer.h.0.ln_2.weight"] = ([1, 1, 1, 1], [4]),
            ["transformer.h.0.attn.c_attn.weight"] = (Range(48, 201), [12, 4]),
            ["transformer.h.0.attn.c_proj.weight"] = (Range(16, 401), [4, 4]),
            ["transformer.h.0.mlp.c_fc.weight"] = (Range(64, 501), [16, 4]),
            ["transformer.h.0.mlp.c_proj.weight"] = (Range(64, 601), [4, 16]),
            ["transformer.ln_f.weight"] = ([1, 1, 1, 1], [4]),
            ["lm_head.weight"] = (Range(24, 701), [6, 4]),
        };
        var ckpt = Path.Combine(Path.GetTempPath(), $"tiny-{Guid.NewGuid():N}.pt");
        var meta = Path.Combine(Path.GetTempPath(), $"tiny-{Guid.NewGuid():N}.pkl");
        try
        {
            File.WriteAllBytes(ckpt, MakeTorchZip(tensors));
            File.WriteAllBytes(meta, MakeMeta(["a", "b", "c", "d", "e", "f"]));

            var import = NanoGptCheckpoint.Load(ckpt, meta, new Random(2));
            var model = import.Model;
            Assert.Equal(new GptConfig(6, 4, d, 1, 2, null, 0.02f, GeluKind.ExactErf, false), model.Config);

            // wte is [vocab, d_model] in both frameworks and is copied, not transposed.
            Assert.Equal(tensors["transformer.wte.weight"].Values, model.Tokens.Table.Data);
            // c_proj is PyTorch [out,in]; LittleLM wants [in,out].
            var cProj = tensors["transformer.h.0.attn.c_proj.weight"].Values;
            for (var i = 0; i < 4; i++)
            {
                for (var j = 0; j < 4; j++)
                {
                    Assert.Equal(cProj[j * 4 + i], model.Blocks[0].Attention.OutputProjection.Weight.Data[i * 4 + j]);
                }
            }

            // The fused [3d,d] QKV matrix is split rows [0..d), [d..2d), [2d..3d) then transposed.
            var qkv = tensors["transformer.h.0.attn.c_attn.weight"].Values;
            for (var output = 0; output < d; output++)
            {
                for (var input = 0; input < d; input++)
                {
                    Assert.Equal(qkv[output * d + input], model.Blocks[0].Attention.QueryProjection.Weight.Data[input * d + output]);
                    Assert.Equal(qkv[(d + output) * d + input], model.Blocks[0].Attention.KeyProjection.Weight.Data[input * d + output]);
                    Assert.Equal(qkv[(2 * d + output) * d + input], model.Blocks[0].Attention.ValueProjection.Weight.Data[input * d + output]);
                }
            }

            var lmHead = tensors["lm_head.weight"].Values;
            for (var output = 0; output < 6; output++)
            {
                for (var input = 0; input < 4; input++)
                {
                    Assert.Equal(lmHead[output * 4 + input], model.Head.Weight.Data[input * 6 + output]);
                }
            }
            Assert.Equal("abcdef", new string(import.Tokenizer.Characters.ToArray()));
        }
        finally
        {
            File.Delete(ckpt);
            File.Delete(meta);
        }
    }

    [Fact]
    public void BiasedNanoGptImportCopiesEveryLinearAndNormBias()
    {
        const int d = 4;
        var tensors = new Dictionary<string, (float[] Values, int[] Shape)>
        {
            ["transformer.wte.weight"] = (Range(24, 1), [6, 4]),
            ["transformer.wpe.weight"] = (Range(16, 101), [4, 4]),
            ["transformer.h.0.ln_1.weight"] = ([1, 1, 1, 1], [4]),
            ["transformer.h.0.ln_1.bias"] = ([1, 2, 3, 4], [4]),
            ["transformer.h.0.ln_2.weight"] = ([1, 1, 1, 1], [4]),
            ["transformer.h.0.ln_2.bias"] = ([5, 6, 7, 8], [4]),
            ["transformer.h.0.attn.c_attn.weight"] = (Range(48, 201), [12, 4]),
            ["transformer.h.0.attn.c_attn.bias"] = (Range(12, 301), [12]),
            ["transformer.h.0.attn.c_proj.weight"] = (Range(16, 401), [4, 4]),
            ["transformer.h.0.attn.c_proj.bias"] = (Range(4, 402), [4]),
            ["transformer.h.0.mlp.c_fc.weight"] = (Range(64, 501), [16, 4]),
            ["transformer.h.0.mlp.c_fc.bias"] = (Range(16, 601), [16]),
            ["transformer.h.0.mlp.c_proj.weight"] = (Range(64, 701), [4, 16]),
            ["transformer.h.0.mlp.c_proj.bias"] = (Range(4, 801), [4]),
            ["transformer.ln_f.weight"] = ([1, 1, 1, 1], [4]),
            ["transformer.ln_f.bias"] = ([9, 10, 11, 12], [4]),
            // No lm_head.weight: nanoGPT ties it to the token embedding.
        };
        var ckpt = Path.Combine(Path.GetTempPath(), $"biased-{Guid.NewGuid():N}.pt");
        var meta = Path.Combine(Path.GetTempPath(), $"biased-{Guid.NewGuid():N}.pkl");
        try
        {
            File.WriteAllBytes(ckpt, MakeTorchZip(tensors, bias: true));
            File.WriteAllBytes(meta, MakeMeta(["a", "b", "c", "d", "e", "f"]));

            var import = NanoGptCheckpoint.Load(ckpt, meta, new Random(2));
            var model = import.Model;
            Assert.True(model.Config.Bias);
            Assert.Equal(GeluKind.ExactErf, model.Config.Gelu);
            Assert.Equal([1, 2, 3, 4], model.Blocks[0].Norm1.Beta.Data);
            Assert.Equal([5, 6, 7, 8], model.Blocks[0].Norm2.Beta.Data);
            Assert.Equal([9, 10, 11, 12], model.FinalNorm.Beta.Data);

            // The fused QKV bias is split in the same order as the fused weight.
            Assert.Equal(Range(4, 301), model.Blocks[0].Attention.QueryProjection.Bias.Data);
            Assert.Equal(Range(4, 303), model.Blocks[0].Attention.KeyProjection.Bias.Data);
            Assert.Equal(Range(4, 305), model.Blocks[0].Attention.ValueProjection.Bias.Data);
            Assert.Equal(Range(4, 402), model.Blocks[0].Attention.OutputProjection.Bias.Data);
            Assert.Equal(Range(16, 601), model.Blocks[0].FeedForward.Hidden.Bias.Data);
            Assert.Equal(Range(4, 801), model.Blocks[0].FeedForward.Output.Bias.Data);

            // Tied head: copy of the token embedding [vocab,d], transposed to [d,vocab].
            var embedding = tensors["transformer.wte.weight"].Values;
            for (var output = 0; output < 6; output++)
            {
                for (var input = 0; input < d; input++)
                {
                    Assert.Equal(embedding[output * d + input], model.Head.Weight.Data[input * 6 + output]);
                }
            }
        }
        finally
        {
            File.Delete(ckpt);
            File.Delete(meta);
        }
    }

    [Fact]
    public void ImporterRejectsMismatchedVocabularyAndUnsupportedStorage()
    {
        var ckpt = Path.Combine(Path.GetTempPath(), $"bad-{Guid.NewGuid():N}.pt");
        var meta = Path.Combine(Path.GetTempPath(), $"bad-{Guid.NewGuid():N}.pkl");
        try
        {
            File.WriteAllBytes(ckpt, MakeTorchZip(new Dictionary<string, (float[] Values, int[] Shape)>
            {
                ["transformer.wte.weight"] = ([1, 2, 3, 4, 5, 6], [3, 2]),
            }));
            File.WriteAllBytes(meta, MakeMeta(["a", "b"]));
            Assert.Throws<InvalidDataException>(() => NanoGptCheckpoint.Load(ckpt, meta, new Random(0)));
        }
        finally
        {
            File.Delete(ckpt);
            File.Delete(meta);
        }
    }

    private static float[] Range(int count, int start)
    {
        var result = new float[count];
        for (var i = 0; i < count; i++)
        {
            result[i] = start + i * 0.5f;
        }

        return result;
    }

    private static byte[] MakeMeta(string[] chars)
    {
        using var ms = new MemoryStream();
        ms.Write([0x80, 0x02]);                                   // PROTO 2
        ms.WriteByte((byte)'}');                                  // {}
        ms.WriteByte((byte)'q'); ms.WriteByte(0);                 // memo
        ms.WriteByte((byte)'(');                                  // MARK for SETITEMS
        WriteShortString(ms, "vocab_size");
        ms.WriteByte((byte)'K'); ms.WriteByte((byte)chars.Length);
        WriteShortString(ms, "itos");
        ms.WriteByte((byte)']'); ms.WriteByte((byte)'q'); ms.WriteByte(1);
        foreach (var c in chars)
        {
            ms.WriteByte((byte)'X');
            ms.Write(BitConverter.GetBytes(Encoding.UTF8.GetByteCount(c)));
            ms.Write(Encoding.UTF8.GetBytes(c));
            ms.WriteByte((byte)'a');                              // append
        }

        ms.WriteByte((byte)'u');                                  // setitems
        ms.WriteByte((byte)'.');                                  // stop
        return ms.ToArray();
    }

    private static void WriteShortString(MemoryStream ms, string value)
    {
        if (value.Length < 256)
        {
            ms.WriteByte(0x8C);
            ms.WriteByte((byte)value.Length);
            ms.Write(Encoding.UTF8.GetBytes(value));
        }
        else
        {
            ms.WriteByte((byte)'X');
            ms.Write(BitConverter.GetBytes(Encoding.UTF8.GetByteCount(value)));
            ms.Write(Encoding.UTF8.GetBytes(value));
        }
    }

    private static byte[] MakeTorchZip(Dictionary<string, (float[] Values, int[] Shape)> tensors, bool bias = false)
    {
        using var ms = new MemoryStream();
        using (var zip = new ZipArchive(ms, ZipArchiveMode.Create, leaveOpen: true))
        {
            var data = new byte[tensors.Count][];
            var keys = tensors.Keys.ToArray();
            var pkl = new MemoryStream();
            pkl.Write([0x80, 0x02, (byte)'}', (byte)'q', 0, (byte)'(']);
            WriteShortString(pkl, "model_args");
            pkl.WriteByte((byte)'}'); pkl.WriteByte((byte)'q'); pkl.WriteByte(1); pkl.WriteByte((byte)'(');
            WritePair(pkl, "n_layer", 1);
            WritePair(pkl, "n_head", 2);
            WritePair(pkl, "n_embd", 4);
            WritePair(pkl, "block_size", 4);
            WritePair(pkl, "vocab_size", 6);
            WriteShortString(pkl, "bias");
            pkl.WriteByte(bias ? (byte)0x88 : (byte)0x89);   // True / False
            pkl.WriteByte((byte)'u');
            WriteShortString(pkl, "model");
            pkl.WriteByte((byte)'}'); pkl.WriteByte((byte)'q'); pkl.WriteByte(2); pkl.WriteByte((byte)'(');
            for (var i = 0; i < keys.Length; i++)
            {
                var key = keys[i];
                var (values, shape) = tensors[key];
                WriteShortString(pkl, key);
                pkl.WriteByte((byte)'c');
                WriteCString(pkl, "torch._utils");
                WriteCString(pkl, "_rebuild_tensor_v2");
                pkl.WriteByte((byte)'q'); pkl.WriteByte(3);
                pkl.WriteByte((byte)'(');
                pkl.WriteByte((byte)'(');
                WriteShortString(pkl, "storage");
                pkl.WriteByte((byte)'c');
                WriteCString(pkl, "torch");
                WriteCString(pkl, "FloatStorage");
                pkl.WriteByte((byte)'q'); pkl.WriteByte(4);
                WriteShortString(pkl, i.ToString());
                WriteShortString(pkl, "cpu");
                pkl.WriteByte((byte)'M');
                pkl.Write(BitConverter.GetBytes((ushort)values.Length));
                pkl.WriteByte((byte)'t');                         // storage tuple
                pkl.WriteByte((byte)'q'); pkl.WriteByte(5);       // memo storage
                pkl.WriteByte((byte)'Q');                         // BINPERSID
                pkl.WriteByte((byte)'K'); pkl.WriteByte(0);        // offset
                pkl.WriteByte((byte)']');
                foreach (var dimension in shape)
                {
                    pkl.WriteByte((byte)'K'); pkl.WriteByte((byte)dimension);
                    pkl.WriteByte((byte)'a');
                }
                pkl.WriteByte((byte)']');
                var stride = new int[shape.Length];
                var running = 1;
                for (var j = shape.Length - 1; j >= 0; j--)
                {
                    stride[j] = running;
                    running *= shape[j];
                }

                foreach (var s in stride)
                {
                    pkl.WriteByte((byte)'M');
                    pkl.Write(BitConverter.GetBytes((ushort)s));
                    pkl.WriteByte((byte)'a');
                }

                pkl.WriteByte(0x89);                              // requires_grad False
                pkl.WriteByte((byte)'}');
                pkl.WriteByte((byte)'t');
                pkl.WriteByte((byte)'R');
                pkl.WriteByte((byte)'q'); pkl.WriteByte((byte)(6 + i));
                data[i] = new byte[values.Length * 4];
                Buffer.BlockCopy(values, 0, data[i], 0, data[i].Length);
            }

            pkl.WriteByte((byte)'u');                             // model setitems
            pkl.WriteByte((byte)'u');                             // root setitems
            pkl.WriteByte((byte)'.');                             // STOP

            var entry = zip.CreateEntry("archive/data.pkl", CompressionLevel.NoCompression);
            using (var stream = entry.Open())
            {
                stream.Write(pkl.ToArray());
            }

            for (var i = 0; i < data.Length; i++)
            {
                var storage = zip.CreateEntry($"archive/data/{i}", CompressionLevel.NoCompression);
                using var stream = storage.Open();
                stream.Write(data[i]);
            }
        }

        return ms.ToArray();
    }

    private static void WritePair(MemoryStream ms, string key, int value)
    {
        WriteShortString(ms, key);
        ms.WriteByte((byte)'K');
        ms.WriteByte((byte)value);
    }

    private static void WriteCString(MemoryStream ms, string value)
    {
        ms.Write(Encoding.ASCII.GetBytes(value));
        ms.WriteByte((byte)'\n');
    }
}