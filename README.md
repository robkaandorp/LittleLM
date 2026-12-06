# LittleLM

A little Large Language Model, built from scratch in C# / .NET 11 — for educational purposes.

LittleLM is a step-by-step reconstruction of a GPT-style decoder-only Transformer. Every piece —
tensors, the autograd engine, neurons, dense layers, embeddings, attention, the training loop — is
written by hand in plain C#, with no machine-learning libraries, so that nothing is hidden behind an
abstraction. The goal is **understanding**, not performance.

> The companion design document lives in [`docs/DESIGN.md`](docs/DESIGN.md). It explains the mental
> model, the architecture we are building, the implementation plan and the decisions we make along
> the way. It is updated at every milestone.

## Why?

Most explanations of LLMs are either a high-level metaphor ("it predicts the next word") or a wall of
linear algebra. There is a gap in the middle, and the best way to close it is to build the thing
yourself, one layer at a time (pun intended), in a language you already know.

## What will it do?

By the end of the roadmap, LittleLM will be a small character-level language model (a few hundred
thousand to ~1M parameters) that can be trained on a laptop in minutes on a small corpus such as
*Tiny Shakespeare*, and will generate plausible-looking text:

```
dotnet run --project src/LittleLM.Cli -- train --data data/tiny-shakespeare.txt --steps 2000
dotnet run --project src/LittleLM.Cli -- sample --prompt "ROMEO:" --max-tokens 300
```

*(Commands shown are the target interface; they come online as the milestones below land.)*

## Roadmap

Each milestone builds on the previous one and is designed to be understood on its own. Detailed
deliverables and acceptance criteria for each are in the [design document](docs/DESIGN.md#5-milestones).

| # | Milestone | What you will learn |
|---|-----------|---------------------|
| M0 | ✅ Project scaffold | Solution layout, test project, file-based experiments |
| M1 | ✅ Tensors & math | Shapes, strides, elementwise ops, matrix multiplication, softmax |
| M2 | ✅ Autograd engine | Computation graphs, reverse-mode differentiation, chain rule |
| M3 | ✅ Neuron → dense layer → MLP | Weights, biases, activations, why non-linearity matters, SGD |
| M4 | ✅ Tokens & embeddings | Tokenization, learned lookup tables, positional information |
| M5 | Attention | Queries, keys, values, causal masking, multi-head attention |
| M6 | Transformer block | Residual connections, layer norm, stacking blocks, output head |
| M7 | Training a GPT | Next-token prediction, cross-entropy, AdamW, learning-rate schedules |
| M8 | Generation | Sampling, temperature, top-k / nucleus, the autoregressive loop |
| M9 | Performance | SIMD with `Vector<T>`, allocations, parallelism, profiling |
| M10 | Stretch goals | Checkpoint import, evaluation, KV cache, mixed precision |

**Current status: M4 done — tokens and embeddings.** Next up: M5, attention.

## Project layout

```
LittleLM.slnx              # solution (the XML solution format, .NET 11 default)
Directory.Build.props      # shared settings: net11.0, C# 15, nullable, warnings as errors
global.json                # pins the .NET 11 SDK
├── src/
│   ├── LittleLM.Core/       # tensors, autograd, layers, model, training (class library)
│   └── LittleLM.Cli/        # command-line front end: train, sample, inspect
├── tests/
│   └── LittleLM.Tests/      # xUnit v3 tests, including numerical gradient checks
├── experiments/             # single-file C# scripts (dotnet run experiments/xxx.cs)
├── data/                    # small training corpora (not committed if large)
└── docs/
    └── DESIGN.md            # the design document
```

## Getting started

**Prerequisites:** [.NET 11 SDK](https://dotnet.microsoft.com/download/dotnet/11.0) or newer.
No other dependencies for building and running — in particular no ML libraries, no Python, no GPU.
(The test project uses xUnit v3; those are the only NuGet packages in the repository.)

```bash
dotnet build          # build everything
dotnet test           # run the tests
dotnet run --project src/LittleLM.Cli -- --help
```

Single-file experiments can be run directly without a project, which is handy while exploring a concept:

```bash
dotnet run experiments/hello-tensor.cs
```

### Training data

Experiments from milestone M4 onwards use *Tiny Shakespeare* (1 MB). It is downloaded, not committed:

```bash
curl -o data/tiny-shakespeare.txt https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
```

## Design principles

1. **Explicit over clever.** Prefer the readable loop over the opaque trick. Optimizations come last (M9) and
   are measured against a baseline.
2. **One new idea at a time.** Each milestone introduces a single concept and is verified by tests before moving on.
3. **Numbers must match.** Every differentiable operation is checked against a numerical gradient; every
   layer is checked against a hand-computed example.
4. **Zero external dependencies.** Only the .NET base class library, so everything you see is something you can read.
5. **Small enough to read in an afternoon.** The whole model should fit in a few hundred lines.

## References

- Vaswani et al., [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762) (2017) — the Transformer.
- Radford et al., [*Language Models are Unsupervised Multitask Learners*](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) (2019) — GPT-2.
- Andrej Karpathy, [*Neural Networks: Zero to Hero*](https://karpathy.ai/zero-to-hero.html) — in particular
  [*Let's build GPT*](https://www.youtube.com/watch?v=kCc8FmEb1nY), [micrograd](https://github.com/karpathy/micrograd)
  and [nanoGPT](https://github.com/karpathy/nanoGPT).
- Jay Alammar, [*The Illustrated Transformer*](https://jalammar.github.io/illustrated-transformer/).
- Alexander Rush, [*The Annotated Transformer*](https://nlp.seas.harvard.edu/2018/04/03/attention.html).
- 3Blue1Brown, [*But what is a GPT?*](https://www.youtube.com/watch?v=wjZofJX0v4M) and the follow-up videos on attention.

A longer, annotated list is in the design document.

## License

[MIT](LICENSE)
