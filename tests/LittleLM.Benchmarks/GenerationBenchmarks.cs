using BenchmarkDotNet.Attributes;
using LittleLM.Core;

namespace LittleLM.Benchmarks;

/// <summary>
/// M10's generation comparison: the M8 whole-window pass against the M10 KV cache on exactly the same
/// prompt and greedy continuation. <see cref="GenerationBenchmarks.MaxTokens"/> stays within the
/// context for the small model, so the cached run does not hit the absolute-position fallback.
/// </summary>
[Config(typeof(RecordedRunConfig))]
public class GenerationBenchmarks
{
    private Gpt _model = null!;
    private Tokenizer _tokenizer = null!;
    private string _prompt = null!;

    [Params("Small", "Reference")]
    public string Model { get; set; } = "Small";

    [Params(16, 64)]
    public int MaxTokens { get; set; }

    [GlobalSetup]
    public void Setup()
    {
        var config = Model == "Reference" ? GptConfig.Reference(65) : GptConfig.Small(65);
        _model = new Gpt(config, new Random(4));
        _tokenizer = Tokenizer.FromCharacters(new string(Enumerable.Range(32, 65).Select(i => (char)i).ToArray()));
        _prompt = "ROMEO:";
    }

    [Benchmark(Baseline = true, Description = "M8: whole window per token")]
    public string WholeWindow() => Generate(useKvCache: false);

    [Benchmark(Description = "M10: prefill + cached decode")]
    public string KvCache() => Generate(useKvCache: true);

    private string Generate(bool useKvCache) => Generator.Generate(
        _model, _tokenizer, _prompt, MaxTokens, new Random(1), SamplingOptions.Greedy, useKvCache: useKvCache);
}