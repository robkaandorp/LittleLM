# LittleLM — Design Document

> A step-by-step reconstruction of a GPT-style language model in C# / .NET 11, for education.
> This document is the source of truth for *why* and *how* we build what we build. It is updated at every milestone.

**Status:** M10 complete. **Last updated:** milestone 10 (KV cache, nanoGPT import, evaluation; mixed precision deferred).

---

## Contents

1. [Purpose, goals and non-goals](#1-purpose-goals-and-non-goals)
2. [Mental model: from a neuron to a Transformer](#2-mental-model-from-a-neuron-to-a-transformer)
3. [The model we are building](#3-the-model-we-are-building)
4. [Training and generation](#4-training-and-generation)
5. [Milestones](#5-milestones)
6. [Implementation design in C#](#6-implementation-design-in-c)
7. [Decisions log](#7-decisions-log)
8. [Glossary](#8-glossary)
9. [Where each piece comes from](#9-where-each-piece-comes-from)
10. [References](#10-references)

---

## 1. Purpose, goals and non-goals

### Goals

- **Understanding.** Every component is written from scratch so that nothing is hidden. After finishing, a reader
  should be able to explain each tensor in the model, what shape it has, and why it is there.
- **Correctness.** Every operation is verified: shapes by tests, derivatives by numerical gradient checks,
  complete layers by hand-computed examples.
- **A complete loop.** Tokenize → embed → attend → predict → measure loss → backpropagate → update weights →
  generate text. Nothing in the loop is a black box.
- **Readability.** The whole model should fit in a few hundred lines of plain C# that can be read in an afternoon.

### Non-goals

- **Performance records.** We care about performance only as a teaching topic (milestone M9), not as an objective.
- **Scale.** Models of up to a few million parameters, trained on a laptop CPU in minutes. No GPU, no distributed training.
- **Production quality.** No checkpoint compatibility with Hugging Face out of the box (it may become a stretch goal),
  no serving infrastructure, no fine-tuning tooling.
- **Using ML libraries.** No TorchSharp, no ML.NET, no ONNX. Only the .NET base class library.

---

## 2. Mental model: from a neuron to a Transformer

This section records the shared mental model we start from, including the refinements we agreed on in the first
design conversation. It is deliberately written as a correction sequence: what is right, what is incomplete,
and why.

### 2.1 The starting point — "a feed-forward network of fully connected layers"

The intuition we began with:

> An LLM is a neural network, feed-forward, so no loops. Each layer consists of a number of neurons, where each
> neuron is connected to each neuron of the next layer. This connection carries the signal forward and is adapted
> by the value of that connection, which is called the weight.

**Mostly right — and a great starting point.** Here is the scorecard:

| Claim | Verdict | Refinement |
|-------|---------|------------|
| "It is a neural network" | ✅ Correct | — |
| "It is feed-forward, so no loops" | ✅ For one forward pass | A *single* pass through the network is a directed acyclic graph: data flows one way, input to output. But see §2.5 for the loops that *do* exist: residual connections bypass layers, and **generation is a loop around the network**. |
| "Each neuron is connected to each neuron of the next layer" | ✅ For a *dense* layer | This describes a **fully connected (dense / linear) layer**. Transformers are built from these, but they are not the whole story (§2.4). |
| "The connection carries the signal, adapted by its weight" | ✅ Correct, but incomplete | A neuron also has a **bias** term, and — crucially — a **non-linear activation function**. Without the non-linearity, stacking layers would be pointless (§2.2). |
| "The weight is the thing that is adapted" | ✅ Correct | The weights are the **learned parameters**. Training is exactly the process of adjusting them (§4). But note there are *two* different kinds of "weights" in an LLM (§2.6). |

### 2.2 The neuron — weighted sum, bias, non-linearity

A single neuron with `n` inputs computes:

```
y = activation( w₁·x₁ + w₂·x₂ + … + wₙ·xₙ + b )
```

- `x₁ … xₙ` are the inputs (the activations of neurons in the previous layer).
- `w₁ … wₙ` are the **weights** — one per connection. They are what learning adjusts.
- `b` is the **bias** — a per-neuron offset that lets the neuron fire even when all inputs are zero.
- `activation(…)` is a fixed, **non-linear** function, e.g. ReLU (`max(0, z)`) or GELU.

**Why the non-linearity is essential.** If neurons were purely linear, a stack of any number of layers would
collapse into a single linear map: `(x·W₁)·W₂ = x·(W₁·W₂)`. The network would be no more expressive than one layer,
no matter how deep. The non-linearity is what lets depth buy expressiveness. This is the single most important
idea in the whole field, and it is easy to miss because the formulas look so simple.

**A note on "connections".** Thinking of a dense layer as millions of individual wires is correct but unwieldy.
In practice (and in our code) a layer is a **matrix multiplication**: stack all weights into a matrix `W` of shape
`[inputs × outputs]`, and the whole layer computes `Y = X·W + b` for every input vector at once. Each *column* of `W`
is one neuron's weight vector. This shift — from wires to matrices — is what makes neural networks fast, and it is
the first thing we will implement (milestone M1).

### 2.3 Stacking neurons: the multi-layer perceptron (MLP)

Wire dense layers one after another, with non-linearities in between, and you get a **multi-layer perceptron**:

```
input → [Linear → ReLU] → [Linear → ReLU] → … → Linear → output
```

This is a genuine, complete, learnable function approximator. We will build one in milestone M3 and train it to
solve a small problem (XOR, and a tiny regression), so that every idea so far — weights, biases, activations,
loss, gradient descent — is exercised in the smallest possible setting before we add anything Transformer-specific.

### 2.4 What an LLM adds on top of an MLP

A Transformer language model is **not just a stack of dense layers**. It is a stack of **blocks**, where each block
combines two sub-layers — one of which is exactly the MLP from §2.3, and the other is the piece that makes an LLM
an LLM:

1. **Token embeddings.** Text is first split into discrete symbols (tokens). Each token is mapped to a vector by
   looking it up in a learned table. The embedding table *is* a matrix whose rows are learned — effectively a dense
   layer whose input is a one-hot vector.
2. **Positional information.** Dense layers and attention are order-agnostic on their own: shuffle the input tokens
   and the outputs shuffle too. To know *which* word came *where*, we add a learned **positional embedding** to each
   position in the sequence.
3. **Self-attention.** The star of the show. For each token, attention computes how much it should "look at" every
   other token in the context, and produces a weighted average of those tokens' values. Attention is what lets
   information travel *between* positions in the sequence; the MLP only ever processes each position independently.
4. **Residual connections and layer normalisation.** Each sub-layer is wrapped as
   `x = x + SubLayer(LayerNorm(x))`. The `x + …` part is a **residual (skip) connection**: a shortcut around the
   sub-layer, which makes very deep stacks trainable. Layer normalisation keeps the activations in a healthy numeric
   range. These are the "loops" people mean when they say Transformers aren't *strictly* feed-forward in the simple
   sense: they are shortcuts, not cycles, but data does bypass layers.
5. **Output head.** A final linear layer projects each position's vector to a score (**logit**) for every token in
   the vocabulary. A softmax turns the logits into a probability distribution over "what comes next".

### 2.5 "No loops" — three different things that get confused

It is worth separating three meanings of "loop", because they answer the "no loops" intuition precisely:

| Kind of loop | Does it exist in an LLM? | Where |
|--------------|---------------------------|-------|
| **Recurrent loops** (output of step `t` fed back as input to step `t+1` *inside* the network) | ❌ Not in a Transformer | Recurrent networks (RNNs, LSTMs) have them; Transformers replaced them with attention in 2017. This is the sense in which "feed-forward, no loops" is exactly right. |
| **Residual shortcuts** (a layer's input added to its output, bypassing the layer) | ✅ Yes, everywhere | Inside every block (§2.4). These are *acyclic* — the forward pass is still a DAG — but they mean the computation is not a simple chain of layers. |
| **The autoregressive generation loop** | ✅ Yes, outside the network | To generate, we run the network on the text so far, take the prediction for the next token, append it, and run again. The *network* has no loop; the *process* that uses it does. (Milestone M8.) |

So: "feed-forward, no loops" is a correct description of the **network**. It is not a description of **generation**.

### 2.6 Two kinds of "weights" — a crucial distinction

The word *weight* is overloaded in LLM literature, and keeping the two meanings apart prevents a lot of confusion:

| | **Parameters** (connection weights) | **Attention weights** |
|---|---|---|
| What they are | The entries of `W` and `b` in every linear layer, the embedding tables, the layer-norm scales | The numbers computed by the softmax inside attention, for *this particular input* |
| When they change | Only during **training**, by gradient descent | On **every forward pass**, as a function of the input text |
| How many | Fixed by the architecture — the "parameter count" | Sequence-length × sequence-length per head, per block, per example |
| Learned? | Yes — this is "the model" | No — they are *computed* from learned projections (Q, K, V) |

When we say "the model has 800k parameters", we mean the first kind exclusively. When someone shows an attention
heatmap ("the model is looking at the previous noun"), that is the second kind.

### 2.7 The summary mental model

> An LLM is a stack of blocks. Each block lets every token gather information from the other tokens (attention) and
> then think about what it gathered (an MLP), with a shortcut around each step so depth stays trainable. Every arrow
> in the diagram carries a number that was learned by gradient descent from examples of text — and at generation
> time, we run the whole thing in a loop, one token at a time.

---

## 3. The model we are building

A **decoder-only Transformer**, the GPT-2 family architecture. This is what we are aiming at; the milestones in §5
get us there one piece at a time.

### 3.1 Diagram

Drawn with shapes and parameter counts in [`diagrams/gpt-model.svg`](diagrams/gpt-model.svg); the inside of one block in
[`diagrams/transformer-block.svg`](diagrams/transformer-block.svg). In text:

```
 tokens  [batch, context]                                  e.g. "R", "O", "M", "E", "O", ":"
    │
    ├── token embedding  (lookup in a vocab × d_model table) ─┐
    ├── position embedding (lookup in a context × d_model table)├─► x  [batch, context, d_model]
    │                                                        ┘
    ▼
 ┌──────────────────────────────────────────────────────────────────────┐
 │  repeated n_layers times (the "residual stream")                      │
 │                                                                      │
 │      x = x + Attention( LayerNorm(x) )                                │
 │      x = x + MLP( LayerNorm(x) )                                      │
 └──────────────────────────────────────────────────────────────────────┘
    ▼
  LayerNorm
    ▼
  Linear (d_model → vocab)                   "logits"  [batch, context, vocab]
    ▼
  softmax over the vocabulary                probability of every possible next token, per position
```

Inside a single attention head (there are `n_heads` in parallel per block) — drawn with worked numbers in
[`diagrams/attention.svg`](diagrams/attention.svg), and split into heads in [`diagrams/multi-head-attention.svg`](diagrams/multi-head-attention.svg):

```
 q = x·W_q      k = x·W_k      v = x·W_v           [batch, context, d_head]   (learned projections)
 scores  = q·kᵀ / √d_head                         [batch, context, context]  (how relevant is each earlier token?)
 scores  = scores + causal_mask                   (positions > current are set to −∞, so the model cannot peek ahead)
 weights = softmax(scores, over the key axis)     [batch, context, context]  (data-dependent — see §2.6)
 output  = weights · v                            [batch, context, d_head]   (gather the relevant values)
 heads   = concat(head₁ … head_n) · W_o           [batch, context, d_model]
```

Inside the MLP sub-layer:

```
 Linear (d_model → 4·d_model)  →  GELU  →  Linear (4·d_model → d_model)
```

### 3.2 Reference configuration

The configuration we will train first. Tiny by any standard, large enough to learn something interesting on a
small corpus.

| Parameter | Value | Notes |
|-----------|-------|-------|
| Tokenization | character level | Smallest possible vocabulary (~65 symbols for Shakespeare); keeps the embedding table small and the tokenizer trivial (M4). |
| `vocab_size` | 65 | Determined by the corpus. |
| `context_length` | 128 | Maximum number of tokens the model can look back at. |
| `d_model` (embedding width) | 128 | Width of the residual stream. |
| `n_layers` | 4 | Number of Transformer blocks. |
| `n_heads` | 4 | Attention heads per block; `d_head = d_model / n_heads = 32`. |
| `d_ff` (MLP hidden width) | 512 | `4 × d_model`, the conventional ratio. |
| `dropout` | 0.0 | Off (D-008, revisited in D-036): no overfitting was visible at this scale, so it stays off. |
| Precision | `float` (32-bit) | See D-002. |
| **Total parameters** | **826,433** | 198,272 per block × 4 + token embeddings (8,320) + positions (16,384) + final norm (256) + logits head (8,385); see §3.3. |

### 3.3 Parameter count sanity check

Per block: attention has four projections of `d_model × d_model` with biases (`W_q, W_k, W_v, W_o`) = 4·(128² + 128) = 66,048;
the MLP has two matrices with biases, `128×512 + 512` and `512×128 + 128` = 131,712; two layer norms add 2·(128 + 128) = 512.
That is 198,272 per block, × 4 = 793,088. Adding the token embeddings (65·128 = 8,320), the position embeddings (128·128 = 16,384),
the final layer norm (256) and the logits head (128·65 + 65 = 8,385) brings the total to **826,433** — "≈ 0.8 M".
Keeping this arithmetic in mind is useful: it is the first thing to check when a model trains too slowly or
runs out of memory, and it is a test for our own layer implementations: `GptTests.ReferenceConfigurationHasTheHandComputedParameterCount`
builds the model and finds exactly this number, and `GptConfig.ExpectedParameterCount()` states the same arithmetic as a formula.
Two observations the exact numbers make: **64 % of the parameters are in the MLPs**, the part that is "just" a dense
network (§2.3), against 32 % in attention; and the model is small enough that all of it fits in 3.3 MB of floats.

**The configuration M7 actually trains first.** With plain loops a training step on the reference configuration costs about
2.2 s (the M6 experiment), so a few thousand steps take over an hour before M9 speeds the kernels up. M7 therefore adds
`GptConfig.Small`: context 64, `d_model` 64, 2 layers, 4 heads, `d_ff` 128 — **79,553 parameters**, about a tenth —
and the `train` command defaults to it (D-033; `--reference` selects the table above, with the same training settings).

| Training setting | Value | Why (decision) |
|-------------------|-------|----------------|
| Optimiser | AdamW: β₁ 0.9, β₂ 0.95, ε 1e-8, weight decay 0.1 | Adam's step is about `lr` per parameter whatever the gradient's scale; decay only on matrices and embeddings (D-031) |
| Learning rate | peak 3e-3, 100 warm-up steps, then cosine decay to a tenth | Small random models need gentle first steps; the decay settles the last ones (D-032) |
| Batch | 16 random windows of `context + 1` characters (1,024 positions) | Every position of a window is a prediction (D-034) |
| Data | first 90 % of Tiny Shakespeare trained on (1,003,854 tokens), last 10 % only measured (111,540) | A held-out loss is the only honest signal of learning (D-034) |
| Steps | 1,000 by default; 200 reach a held-out loss of 2.44, 600 reach 2.20 | Below the bigram count model (2.48) at about step 160 |

---

## 4. Training and generation

### 4.1 What "learning" means

The model is a function `f(tokens; θ)` with parameters `θ` (all the weights and biases). Training means:

1. Take a chunk of text and present it as `(input, target)` pairs shifted by one token: given `t₀ … tₙ`, predict `t₁ … tₙ₊₁`.
2. Run the forward pass to get a probability distribution over the next token at every position.
3. Measure how wrong it was with a **loss**: cross-entropy, i.e. the negative log-probability the model assigned to
   the *actual* next token, averaged over all positions:
   `L = − (1/N) Σ log p(target_t | tokens_<t)`.
4. Compute, for every parameter, **how much the loss would change if that parameter were nudged** — the gradient
   `∂L/∂θ`. This is done efficiently by **backpropagation**, which is just the chain rule applied backwards through
   the computation graph (M2).
5. Nudge every parameter a small step against its gradient: `θ ← θ − lr · ∂L/∂θ`. This is **gradient descent**.
6. Repeat thousands of times with different chunks. The optimiser starts as plain SGD (M3) and becomes **AdamW** (M7).

That is all "learning" is: adjusting connection weights by following gradients. No rules are written by hand; the
structure is fixed, and the weights are found by optimisation.

**As built in M7**, each step is one method call, in this order: `DataLoader.NextBatch()` (step 1: 16 random
windows of `context + 1` characters, as `(inputs, targets)`), `Gpt.LossOn(batch)` (steps 2–3: the logits at
every position and their mean cross-entropy against the targets), `loss.Backward()` (step 4, the engine of M2),
then `AdamW.Step()` after the schedule has set the learning rate (steps 5–6). `Trainer.Step` chains them and
throws on a non-finite loss; `Trainer.Fit` repeats them, logging the training loss and, every so often, the
loss on held-out text. Two things in that loop are not in the six steps above and matter as much:

- **The batch is random windows, not a stream.** Each step sees 16 windows drawn at random from the training text,
  so every parameter is updated from a different slice of the corpus each time; one pass over a million characters
  is about a thousand steps.
- **Validation loss, not training loss, is the measure.** The last 10 % of the corpus is never trained on. The loss
  on that text says whether the model learned the *language* or memorised the *training text*; the training loss
  cannot tell the difference. The two are compared against two count-based baselines (`Baselines.UnigramLoss`,
  `Baselines.BigramLoss`) so that "the loss fell" can be read as "the model now knows more than a letter count".

### 4.2 Generation — the loop around the network

```
text := prompt
repeat max_tokens times:
    logits := f(text[-context_length:])          // one forward pass over the last context_length tokens
    p      := softmax(logits[last position] / temperature)
    next   := sample(p, with top_k / nucleus filtering)
    text   := text + next
```

Because each step depends on the previous one, generation is inherently sequential — one token at a time — even
though training is fully parallel over positions. This asymmetry (parallel training, sequential inference) is a
defining property of autoregressive language models. `temperature`, `top_k` and nucleus sampling are ways of
controlling how adventurous the sampling is; they change *which* token is picked, not the model.

**As built in M8**, the two lines inside the loop are `Text/Sampler.cs` and the loop around them is
`Text/Generator.cs`:

- `Generator.Generate(model, tokenizer, prompt, maxTokens, random, options)` runs the model on the last
  `ContextLength` tokens (a longer prompt is cut to those), takes the logits of the *last* position, asks the
  sampler for a token, appends it, and repeats — one forward pass per character, under `GradMode.NoGrad()`.
- `Sampler.Probabilities(logits, options)` is the `sample(p, …)` line in four steps (D-039): **temperature**
  (divide the logits by `T`; `T = 0` is greedy decoding, the arg-max, which is also what `T → 0` approaches),
  **top-k** (keep the `k` highest scores, set the rest to −∞ before the softmax, so they get exactly 0), a
  numerically stable **softmax**, then the **nucleus** (keep the most likely tokens until their probability
  reaches `p`, drop the rest, renormalise). `Sampler.Draw` turns one uniform random number into one token.
- The CLI's `sample` command loads a checkpoint (which since M8 carries its vocabulary, D-038) and prints
  characters as they are produced; the defaults are temperature 0.8 and top-k 40, nanoGPT-like values for a
  65-symbol vocabulary.

Three facts worth knowing about the result:

- **Greedy decoding repeats itself.** After 200 training steps the most likely continuation of "The" is " the", and
  the most likely continuation of "the" is " the" again: `The the the the …`. Sampling from the distribution
  breaks the loop, at the price of stranger mistakes; this is the trade-off the three knobs control.
- **The filters remove the long tail, not the head.** A character model at this stage gives every one of the 65
  symbols a little probability; a symbol at 1 % is drawn once in a hundred characters and is mostly wrong. Top-k
  cuts at a fixed count, the nucleus at a fixed probability mass, so the nucleus keeps fewer candidates when the
  model is sure and more when it is guessing.
- **Generation costs one forward pass per token — but M10 made that pass one position wide.** The M8 loop ran
  over the whole context window, so a token cost as much as a training step of a batch of one: 300 tokens took
  about a second for the small model in a Release build. Since M10 the prompt is prefilled once and subsequent
  characters are decoded from the KV cache (D-046). The exception is the sliding window: LittleLM's absolute
  position embeddings make every cached key/value stale when the window moves, so the generator falls back to
  the M8 whole-window pass once the context fills (D-047).

---

## 5. Milestones

Each milestone has a **concept**, **deliverables** and **acceptance criteria**. We do not move on until the
acceptance criteria are met and this document is updated.

### M0 — Project scaffold ✅
- **Concept:** solution layout, test project, how to run single-file experiments.
- **Deliverables:** `LittleLM.slnx`, `src/LittleLM.Core`, `src/LittleLM.Cli`, `tests/LittleLM.Tests` (xUnit v3),
  `experiments/` folder, `global.json` pinning the SDK.
- **Acceptance:** `dotnet build` and `dotnet test` are green; `dotnet run experiments/hello-tensor.cs` prints a number.
- **Outcome (done):** build 0 warnings / 0 errors, 6 tests green, CLI prints help and version, experiment runs.
  - `dotnet new sln` on .NET 11 produces `.slnx` (XML) by default rather than `.sln`; kept, see D-009.
  - `dotnet new xunit --xunit-version v3` gives xUnit v3 with the Microsoft.Testing.Platform runner
    (`xunit.v3.mtp-v2` 3.2.2) — the only NuGet packages in the repository.
  - A shared `Directory.Build.props` turns warnings into errors (D-010). It immediately paid off: the CA2014
    analyzer rejected a `stackalloc` inside a loop in the first experiment.
  - `src/LittleLM.Core` starts with one deliberate primitive, `VectorMath.Dot` (scalar loop), so the test project has
    something real to exercise; M9 adds a SIMD path next to it and measures the difference.
  - `experiments/hello-tensor.cs` shows that a row-major flat array *is* a matrix and that matrix multiplication is
    a grid of dot products — the two ideas M1 formalises in a `Tensor` type.

### M1 — Tensors and math ✅
- **Concept:** a tensor is a flat array plus a shape; operations are loops over it.
- **Deliverables:** `Tensor` (flat `float[]`, `int[]` shape, row-major strides), elementwise add/sub/mul,
  scalar ops, `Sum`/`Mean`/`Max`, transpose, `MatMul` (naive triple loop), numerically stable `Softmax`.
- **Acceptance:** shape tests for every op; `MatMul` verified against a hand-computed 2×3 · 3×2 example;
  `Softmax` of `[1000, 1000, 1000]` returns `[⅓, ⅓, ⅓]` without overflow.
- **Outcome (done):** 59 tests green, build clean. Files: `Tensor.cs` (type, indexing, elementwise, reductions),
  `TensorMath.cs` (matmul, transpose, bias add, softmax), `Format.cs` (debug printing). Experiment:
  `experiments/matmul-cost.cs`.
  - **Matmul shapes.** `[m,k]·[k,n]`, matrix·vector, vector·matrix, fully batched `[b,m,k]·[b,k,n]`, and —
    added because every layer needs it — a batch times one **shared** matrix `[b,m,k]·[k,n]`. Mismatched
    non-empty batch dimensions are an error (no implicit broadcasting, D-003). Rank-1·rank-1 is refused:
    that is `Dot`.
  - **Loop order.** The matmul iterates `i, k, j` instead of the textbook `i, j, k`, so the innermost loop
    reads B and writes C contiguously. Still a plain triple loop in the M1 baseline; M9 keeps it as
    `MatMulNaive` and benchmarks the SIMD replacement against it.
  - **Bias is explicit.** `TensorMath.AddToRows(x, bias)` adds a vector to every last-axis slice. No
    shape-broadcasting machinery; the design-doc rule held up well.
  - **Negative axes are rejected.** A first draft treated *any* negative axis in `Sum(axis)` as "reduce
    everything", so `Sum(-2)` silently behaved like `Sum()`. Caught by a test; now `ShapeException`.
  - **Hand checks caught two author errors, not code errors.** Expected values for `A·swap` (columns vs. rows)
    and for one entry of a 2×3·3×2 product were miscomputed on paper; the tests disagreed, the code was right.
    The lesson is recorded in §6.6: write the hand computation down *in* the test so it can be audited.
  - **Baseline for M9** (`matmul-cost.cs`, this machine, single thread): ≈1.7 GFLOP/s and ≈8× time per
    doubling of n, i.e. the expected cubic cost. n=512: ≈157 ms; n=1024: ≈1.2 s. These original M1 numbers are
    the historical baseline; this experiment now calls `MatMulNaive` explicitly so it remains one.

### M2 — Autograd engine ✅
- **Concept:** every operation records its inputs and knows how to propagate a gradient backwards; `Backward()` walks the graph in reverse topological order.
- **Deliverables:** `Tensor` gains `RequiresGrad`, `Grad`, and a `Backward()` method; operations add, mul, matmul, neg, exp, log, sum, mean, relu, gelu, layernorm, softmax/cross-entropy; a `NoGrad` mode for inference.
- **Acceptance:** numerical gradient check (central differences) passes for every op and for a composition of them; `y = x·W + b` with `x=[1,2]`, `W=[[1,2],[3,4]]`, `b=[0.5,−0.5]` matches a hand computation.
- **Outcome (done):** 122 tests green (59 existing + 63 new), build clean. Files: `Autograd/Tensor.Autograd.cs` (graph,
  `Backward`, `Track`, `GradMode`-aware recording), `Autograd/GradMode.cs`, `Autograd/Functions.cs` (relu, tanh, exp,
  log, sigmoid, gelu, layer norm, cross-entropy); `TensorMath` (matmul, transpose, bias add, softmax) and the
  `Tensor` elementwise/reduction ops gained backward passes. Tests: `GradientCheck.cs` (the checker),
  `GradientCheckTests` (40 derivative checks, incl. an attention-shaped composition and a two-layer MLP),
  `AutogradTests` (hand-computed gradients, accumulation, NoGrad, deep chains). Experiment:
  `experiments/autograd-walkthrough.cs` — prints every gradient of a small graph, matches one against the
  numerical estimate, and fits a line with gradient descent (w → 2.0009, b → 0.99786).
  - **Bugs the gradient check found in the matmul backward pass** (two of the four shared/batched
    combinations): a shared `A` times a batched `B` overwrote `A`'s gradient per batch instead of summing;
    the symmetric case for `B`'s gradient produced one matrix instead of one per batch. Both fixed and
    pinned by tests `MatMulSharedMatrixTimesBatch` / `MatMulBatchTimesSharedMatrix`.
  - **A bug the tests found in the engine**: a second `Backward()` on the same graph doubled the leaf
    gradient because intermediates kept theirs. Now PyTorch semantics (D-016).
  - **A bug that disabled everything**: the `AsyncLocal` "enabled" flag read as `false` on test threads (D-015).
  - **`Reshape` was a gradient hole** (D-019). Fixed before attention needs it.
  - The float32 gradient-check tolerance is 2e-3 absolute with h = 1e-2, not 1e-4 (D-017). GELU uses the
    GPT-2 tanh form because .NET has no `erf` (D-018).

### M3 — Neuron → dense layer → MLP ✅
- **Concept:** a layer is a matrix multiplication with a bias; an MLP is layers interleaved with non-linearities; training is gradient descent on a loss.
- **Deliverables:** `Linear` (with Xavier/Kaiming-style initialisation), `ReLU`, `GELU`, `Mlp`, `Sgd` optimiser, `MeanSquaredError` and `CrossEntropy` losses.
- **Acceptance:** a 2-layer MLP learns XOR to < 1% error in < 5k steps; the same MLP fits a tiny regression;
  a plot/log of the loss shows a smooth decrease; removing the hidden non-linearity makes XOR **unlearnable** (we test this explicitly — it demonstrates §2.2).
- **Outcome (done):** 148 tests green (+26), build clean. Files: `Layers/Init.cs` (Gaussian via Box–Muller, Xavier,
  Kaiming), `Layers/ILayer.cs` (`ILayer`, `ParameterCount`, `ZeroGrad`, `ForwardNoGrad`, `HasNonFiniteParameters`),
  `Layers/Linear.cs`, `Layers/Mlp.cs`, `Training/Losses.cs` (MSE, MAE), `Training/Optimizer.cs` (`Optimizer` base,
  `Sgd`), `Training/Train.cs` (`Step`, `Fit`). Experiment: `experiments/xor-mlp.cs`.
  - **XOR:** `Mlp(2, 8, 1)` with ReLU and SGD (lr 0.1) reaches MSE ≈ 1e-7 by step 250 — far inside the
    < 1 % within < 5 k steps criterion. The sine regression (`Mlp(1, 16, 1)`, tanh, lr 0.05) reaches MSE < 0.01
    within 2000 steps, two orders of magnitude below its start.
  - **Without the non-linearity** the same network converges to MSE = 0.25 *exactly*: it predicts ½ for all
    four inputs, which is the optimum of the best linear fit. A companion test verifies the algebra behind it:
    `(x·W₁)·W₂ = x·(W₁·W₂)`. The hidden activations of the trained ReLU model show four distinct patterns — the
    "folding" of the input space that a line cannot do.
  - **Layers as objects.** `ILayer.Forward` + `Parameters()` is the convention every later layer (embedding,
    attention, block) follows; `ParameterCount()` is the number the design's §3.3 arithmetic will be checked against (M6).
  - Initialisation is selectable per layer: Kaiming for ReLU hidden layers, Xavier for tanh and outputs (D-020).

### M4 — Tokens and embeddings ✅
- **Concept:** text becomes integer IDs; IDs become vectors via a learned table; positions become vectors too.
- **Deliverables:** character-level `Tokenizer` (build vocabulary from corpus, encode/decode), `Embedding` layer
  (implemented as index lookup **and** as one-hot × matrix, with a test showing they are identical), `PositionalEmbedding`.
- **Acceptance:** encode(decode(text)) round-trips any text; the embedding lookup equals the one-hot matmul; the
  parameter count equals `vocab·d_model`; a test demonstrates that without positional embeddings the model's
  output is invariant to shuffling the input order.
- **Outcome (done):** 179 tests green (+31), build clean. Files: `Text/Tokenizer.cs`, `Layers/Embedding.cs`
  (`Embedding`, `PositionalEmbedding`, the gather op with its scatter-add backward), `TensorMath.OneHot`.
  Experiment: `experiments/embeddings.cs` on Tiny Shakespeare (65 symbols, 1.1 M chars; the corpus is downloaded,
  not committed — see README). Tests: `TokenizerTests`, `EmbeddingTests`.
  - **Tokenizer:** vocabulary = distinct characters in code-point order (65 for Shakespeare: space 15 %, `e` 8.5 %,
    `t` 6 %). Encode/decode round-trips; an unknown character is an exception, never a silent substitute.
  - **Lookup = one-hot · table**, verified to the last bit on a small table and within float rounding on a 65×128 one.
    A gather's backward pass is a scatter-add: a token used n times collects n contributions (tested with ids `[2, 0, 2]`).
  - **Interfaces.** Token IDs are integers, not floats, so embeddings cannot go through `ILayer.Forward(Tensor)`.
    `IParameterized` (`Parameters()`) was split out of `ILayer`, and `ParameterCount`/`ZeroGrad`/`HasNonFiniteParameters`
    now accept either (D-021). `Gpt` in M6 will be an `IParameterized` composed of both kinds.
  - **Positions — what the test actually shows (sharper than planned).** Without positions a model is
    *permutation-equivariant*: the output for a token is the same in every slot, so shuffling the input shuffles the
    outputs (exact, up to float rounding). With positions the same token produces a different vector in each slot.
    An honest limitation surfaced by the experiment: a *symmetric* readout such as mean pooling stays order-blind
    even with positions (the position vectors add up to the same constant whatever the order). Positions only pay
    off once the model reads *specific* slots — which is what attention provides in M5. The acceptance test was
    rewritten to state precisely this (D-022), rather than a test that "passed" on rounding noise.

### M5 — Attention ✅
- **Concept:** queries, keys and values; relevance scores; softmax; the causal mask; multiple heads.
- **Deliverables:** `Linear` projections for Q/K/V, `ScaledDotProductAttention` with masking, `MultiHeadAttention`
  with reshape/concat, a visualisation tool that prints an attention matrix for a short sequence.
- **Acceptance:** a single head with known weights reproduces a hand-computed example; the causal mask means
  position `t` has zero attention weight on positions `> t`; gradient checks pass; a 1-layer, 1-head model
  trained on "copy the previous token" succeeds — attention must use the previous token to do it.
- **Outcome (done):** 207 tests green (+28), build clean. Files: `Layers/Attention.cs`
  (`ScaledDotProductAttention`, `MultiHeadAttention`, `AttentionOutput`), `TensorMath.Transpose(t, a, b)`
  (swap any two axes) and `TensorMath.ApplyCausalMask` (−∞ above the diagonal). `PositionalEmbedding`
  gained a `std` argument. Experiment: `experiments/attention.cs`. Tests: `AttentionTests`,
  plus transpose/mask cases in `TensorMathTests`; `GradientCheck.Check(ILayer, x)` checks every parameter of a layer.
  - **No hand-written backward pass anywhere.** Attention is matmul, transpose, scalar multiply, mask, softmax and
    matmul — all engine primitives from M1–M2 — so its gradient *is* the chain rule. Numerical checks pass for
    the attention function (causal and not), for the multi-head layer with respect to its input and to every one of
    its 80 parameters (d_model 4, 2 heads), and for head width 1.
  - **The mask is a bug the gradient check could not see.** The first `ApplyCausalMask` kept `start % n`
    elements per row, which is 0 for every row — it hid everything but key 0. The backward pass was consistent with
    that wrong forward, so every gradient check passed with errors of 1e-5. The "copy the previous token" model
    refused to learn (every row at 100 % on key 0, loss stuck at the unigram value, the query projection's
    gradient exactly 0) and a hand-computed example would have caught it immediately. Lesson added to §6.6:
    a gradient check proves the *backward* matches the *forward*; only a hand computation proves the forward.
  - **Hand computations were wrong twice more** (⅔·20 + ⅓·40 written as 100/3 instead of 80/3; a test that
    forgot to zero a random output projection). The code was right both times.
  - **"Copy the previous token" succeeds with plain SGD in 300 steps.** Alphabet of 6 random symbols, d_model 16,
    context 8, one head: held-out loss < 0.01, accuracy 100 %, for 8 of 8 seeds. The learned attention matrix is a
    stripe of 0.55–0.88 on key `t−1`. The same model *without* the attention layer stays at ln 6 ≈ 1.79 — the
    per-position path cannot know a token it never saw (D-026). On Shakespeare characters (65 symbols, context 12)
    the same architecture reaches 100 % held-out accuracy in 1500 steps; the experiment prints the stripe.
  - **Why `1/√d_head`** is now a measured fact rather than a remark: for ±1 random vectors the scores' spread grows
    from 1.4 (d = 16) to 6.1 (d = 256); the average largest weight per row rises from 0.49 to 0.83 unscaled and stays
    at 0.24 with the scale (uniform would be 0.17).
  - **Shapes.** Attention takes a batch dimension: `[B, T, d_model]` in, `[B, T, d_model]` out, weights
    `[B, H, T, T]` (D-024). The heads are split with `Reshape` + `Transpose(·, 1, 2)` and merged by the inverse;
    a 2-D `Transpose` remains the special case of the general one.
  - **Pictures.** [`diagrams/attention.svg`](diagrams/attention.svg) walks through the hand-computed example
    cell by cell; [`diagrams/multi-head-attention.svg`](diagrams/multi-head-attention.svg) shows the head
    split and merge; [`diagrams/attention-learned.svg`](diagrams/attention-learned.svg) is the experiment's
    output as a heat-map (written by the experiment, deterministic from its seeds). A layout checker that
    estimated every text's box found several overlapping labels in the first drafts — the diagrams were
    never "seen" by their author while being written, so they were checked by arithmetic instead.

### M6 — Transformer block and model ✅
- **Concept:** residual connections, layer normalisation, stacking, the output head.
- **Deliverables:** `LayerNorm`, `TransformerBlock` (pre-norm: `x + Attn(LN(x))`, then `x + Mlp(LN(x))`),
  `Gpt` model class assembling embeddings → blocks → final norm → logits head; a `ParameterCount` utility.
- **Acceptance:** `ParameterCount` matches the hand computation of §3.3; the model runs forward on a batch and
  produces logits of shape `[batch, context, vocab]`; gradient flows to every parameter (no `NaN`, no zero grads);
  a tiny 1-layer model overfits a single sentence.
- **Outcome (done):** 227 tests green (+20), build clean. Files: `Layers/LayerNorm.cs` (a layer with a learned
  scale γ and shift β per feature), `Layers/TransformerBlock.cs` (pre-norm), `Model/GptConfig.cs` (the numbers of
  §3.2 as a record, `ExpectedParameterCount()` as the arithmetic of §3.3), `Model/Gpt.cs` (the assembly and
  `Describe()`), CLI `inspect`. Experiment: `experiments/gpt.cs`. Tests: `GptTests`. Pictures:
  [`diagrams/transformer-block.svg`](diagrams/transformer-block.svg) and
  [`diagrams/gpt-model.svg`](diagrams/gpt-model.svg).
  - **The built model has exactly 826,433 parameters**, and the formula, the hand arithmetic and the model agree
    (`ReferenceConfigurationHasTheHandComputedParameterCount`, `ParameterFormulaMatchesAModelBuiltByHand`).
  - **A fresh stack is almost the identity.** With GPT-2's initialisation (D-029) four blocks change less than a
    quarter of the residual stream's energy; with the two residual projections zeroed a block *is* its shortcut
    (`BlockWithSilentSubLayersIsTheIdentity`). That is why depth is cheap: three blocks overfit "O Romeo, Romeo!
    wherefore art thou Romeo?" as fast as one (`AThreeLayerModelTrainsJustAsEasily`).
  - **The whole model's gradient was checked numerically, every parameter**: 237 scalars of a one-block model against
    central differences (`WholeModelGradientCheck`) — the first check that composes embeddings, attention, both norms,
    the MLP and the head. It needed a tolerance of 4e-3 instead of 2e-3 (D-030): the default step `h = 1e-2` is half
    the size of the model's 0.02-scale weights, and the truncation error that causes grows with depth.
  - **An untrained model scores ln(vocab)** — every logit within a few tenths of zero — and a one-block model
    overfits a 41-character sentence to a loss below 0.05 in 300 steps of plain SGD, after which its greedy
    prediction is the sentence shifted by one token.

### M7 — Training a GPT ✅
- **Concept:** next-token cross-entropy over a batch, mini-batches sampled from the corpus, AdamW, learning-rate warmup and decay, train/validation split.
- **Deliverables:** `DataLoader` producing `(inputs, targets)` batches, `Trainer` with step logging, `AdamW`,
  cosine/linear LR schedule, checkpoint save/load.
- **Acceptance:** **overfit a single batch** to near-zero loss (the standard sanity test); then train on Tiny
  Shakespeare for ~2–5k steps and reach a validation loss clearly below the unigram baseline; loss curves are
  logged; sampling produces Shakespeare-like gibberish.
- **Outcome (done):** 254 tests green (+27), build clean. Files: `Training/Optimizer.cs` (`Sgd`, `AdamW`),
  `Training/LRSchedule.cs` (`WarmupCosine`, `WarmupLinear`, `Constant`), `Training/DataLoader.cs` (`Batch`,
  `DataLoader`, `Baselines`), `Training/Trainer.cs` (`Trainer`, `TrainLog`), `Training/Checkpoint.cs`,
  `Gpt.LossOn(Batch)`, `GptConfig.Small`, CLI `train`. Experiment: `experiments/train.cs`. Tests: `TrainerTests`.
  Picture: [`diagrams/training-loop.svg`](diagrams/training-loop.svg). Measured on the small configuration
  (79,553 parameters, batch 16 × 64, seed 1) unless stated:
  - **Both sanity tests pass.** One batch of 4 windows × 32 characters goes from loss 4.17 to 0.0038 in 100 steps
    (`OverfitOneBatchDrivesTheLossToNearZero`; the test uses a one-block model and reaches 0.004 in 150). After
    200 steps on the corpus the loss on held-out text is **2.44**, after 600 steps **2.20**, against **3.347** for
    the unigram count and **2.482** for the bigram count (111,540 held-out tokens). The bigram count is passed at
    about step 160. A step takes 0.54 s in a Debug build and 0.2 s in Release — about 1,900 or 5,200 characters per second, forward, backward and update.
  - **No overfitting yet.** After 600 steps the loss is 2.17 on training text and 2.21 on held-out text: with
    79,553 parameters and a million characters the model is still learning the language rather than the text.
    Dropout therefore stays off (D-036).
  - **What it says.** Greedy decoding after 200 steps is `The the the the …`: the most likely continuation of
    "The" is " the", and greedy never leaves the most likely path. Drawing each character from the model's
    distribution instead gives `Mint cof o etorster, thin or laroureshafacit han t thifere ar wand d to'd,` —
    English-looking, meaningless: the "Shakespeare-like gibberish" the milestone asked for, reached by sampling
    rather than by arg-max. (The experiment samples with a ten-line preview; the real `Sampler` is M8.)
  - **AdamW against plain SGD, same 150 steps** (one block, width 32, context 32, held-out loss): SGD at lr 0.01
    3.46, lr 0.1 2.77, lr 1.0 2.84, lr 10 diverges (an infinite loss at step 22 — `Trainer` throws); AdamW at
    3e-3 2.61. One learning rate for every parameter against a search for one.
  - **Hand arithmetic went wrong five times in the new tests, the code none** — the opposite of M5's mask:
    a gradient that accumulated because the test forgot `ZeroGrad` (0.8042 instead of 0.8, the exact mistake
    recorded in M5); the schedule floor, which is reached at step `total`, not `total − 1`; a bias, which is
    rank 1 and therefore not decayed; a checkpoint header of 40 bytes written as 16; and 62 validation windows
    of 8 targets (496), written as 499. Each was found by the assertion and fixed in the test.
  - **Two defects the hand tests did find.** `DataLoader` accepted a corpus too short for one training window and
    one validation window (it now says so at construction), and the logged throughput was a cumulative average that
    fell on every log line — the stopwatch was never reset, and validation time was counted as training time.
    Both were noticed by *reading the numbers*, which is now a rule in §6.6.
  - **Checkpoint.** The model is saved as its configuration and raw little-endian floats: 40 bytes of header, then
    4 bytes per parameter and 4 per tensor — 318 KB for the small model, 3.3 MB for the reference one. Round-trip
    is exact (`CheckpointRoundTripsEveryParameterAndThePrediction`).
  - **Picture.** [`diagrams/training-loop.svg`](diagrams/training-loop.svg) shows the six parts of one step around
    the data they come from, with the warm-up/cosine curve drawn from the schedule's own formula.

### M8 — Generation ✅
- **Concept:** sampling from a distribution; controlling randomness; the autoregressive loop.
- **Deliverables:** `Sampler` with greedy, temperature, top-k and nucleus (top-p); `generate(prompt, maxTokens)`.
- **Acceptance:** greedy decoding is deterministic for a fixed model; temperature → 0 approaches greedy;
  top-k = 1 equals greedy; generated text of 300 tokens runs in reasonable time.
- **Outcome (done):** 282 tests green (+27), build clean. Files: `Text/Sampler.cs` (`SamplingOptions`,
  `Sampler.ArgMax` / `Probabilities` / `Draw`), `Text/Generator.cs` (`Generator.Generate`, `NextTokenDistribution`),
  `Training/Checkpoint.cs` version 2 (carries the vocabulary, `LoadedModel`), CLI `sample`. Experiment:
  `experiments/sample.cs`. Tests: `SamplerTests`. Picture: [`diagrams/sampling.svg`](diagrams/sampling.svg).
  Numbers from the small model trained for the default 1,000 steps (held-out loss 2.06).
  - **All four acceptance criteria are tests.** `GreedyGenerationIsDeterministicForAFixedModel`,
    `TemperatureTowardsZeroApproachesGreedy` (at `T = 1e-3` all 30 generated tokens equal the greedy ones),
    `TopOneEqualsGreedyGeneration`, and `ThreeHundredTokensTakeSecondsNotMinutes` (300 tokens of the one-block
    test model in well under a second; the CLI generates 300 characters from the small model in 1.1 s in a
    Release build, 2.8 s in Debug).
  - **Greedy repeats; sampling does not.** After "ROMEO:" the greedy continuation of the 1,000-step model is
    `And the the the the … so the the …`; the same model with temperature 0.3 gives `And the the me the pon
    the his hare and …`; at the CLI default (0.8, top-k 40) `And ought hen me he; ip thou you of an and sible
    at / Mull othise and you en hamstret Oond noth,` — English-looking, meaningless, with Shakespeare's line
    breaks, punctuation and a speaker's colon.
  - **How sure the model is varies by position.** After "ROMEO:" it gives the newline 99 %; a few characters into
    a word its nucleus of 0.9 holds 2 to 18 candidates. A top-k of 40 holds 40 regardless: on average 8.3 against
    40 along a 30-step greedy continuation (`experiments/sample.cs`).
  - **Two real bugs, both caught by hand-computed tests.** (1) `new SamplingOptions()` on a `record struct` with a
    primary constructor and no parameterless constructor is `default` — a temperature of 0, i.e. greedy — so
    three "plain softmax" tests got `[0, 1]`. The type now has an explicit parameterless constructor and a comment.
    (2) The nucleus walked *unnormalised* softmax values, so the first token alone reached any `p` and the nucleus
    was always one token. (The tests that caught it expected `[0.625, 0.375, 0]` and got `[1, 0, 0]`.)
  - **Hand arithmetic wrong three times, and float32 once more.** exp(−100) is 1e−44 in float32, not 0; ties in
    `ArgMax` go to the lower index (the test expected the second of three equal scores); and a nucleus of exactly
    0.8 over probabilities 0.5 + 0.3 keeps all three tokens, because 0.5 + 0.3 is 0.79999998 in float32 — the
    test now uses 0.79. `BinaryWriter.Write(char)` writes UTF-8, one byte for ASCII, so the vocabulary is
    written as 2-byte code units, so its size is predictable: 4 bytes for the count and 2 per symbol (the
    header arithmetic in the test went 16 → 138 → 134 bytes before it matched the file).
  - **Checkpoint version 2.** A model that cannot look up its IDs is useless at generation time, so the 65
    characters travel with the weights (D-038). A version-1 file is refused with a message that says to retrain
    (`CheckpointRefusesAVersionWithoutAVocabulary`).

### M9 — Performance ✅
- **Concept:** where the time actually goes; SIMD; allocations; parallelism.
- **Deliverables:** benchmark suite (BenchmarkDotNet is the one allowed dev-time dependency); `Vector<float>`-based
  dot product and MatMul kernels; allocation audit of the training step; `Parallel.For` over the batch dimension.
- **Acceptance:** before/after numbers documented here; outputs bitwise-identical (or within tolerance) to the naive
  version; a training step is at least 5× faster than the M7 baseline on the reference configuration.
- **Outcome (done):** 295 tests green (+13), build clean. Files: `VectorMath.cs` (SIMD `Dot`, `AddScaled`, scalar
  references), `TensorMath.cs` (`MatMulOptions`, `MatMulNaive`, SIMD/parallel matmul), `Attention.cs` (direct head
  split/merge), `Tensor.Autograd.cs` (weighted `Backward`, thread-local gradient sinks), `Trainer.cs` (batch slices),
  `tests/LittleLM.Benchmarks`, `tests/LittleLM.Tests/PerformanceTests.cs`, `experiments/performance.cs`, and
  [`diagrams/performance.svg`](diagrams/performance.svg). The acceptance run is **8.1× faster** on the reference model
  and **3.8× faster** on the small model; the 5× criterion is met. The details and honest trade-offs follow.
  - **Where the time goes.** M7's general matmul was already `i-k-j`, so the inner loop read B and wrote C
    contiguously, but it still did one scalar multiply-add at a time. The M9 inner loop is
    `destination += factor · source` (`VectorMath.AddScaled`, 8 floats per `Vector<float>` on this AVX2 machine).
    The vector dot product uses 4 accumulators to break the addition dependency chain, a vector-sized main loop
    and a scalar tail; the scalar `ScalarDot` and `ScalarAddScaled` remain as executable references.
  - **Equivalence, not bit-identity.** Float32 addition is not associative, so changing its order changes the last
    bits. The fast paths agree with the scalar references within tolerance: dot products (including every length
    around the vector width), AXPY, shared/batched matmul values, and matmul gradients. Parallel matmul rows are
    independently writable and therefore match the serial kernel **bitwise**. Direct head split/merge is an exact
    permutation and matches the old `Reshape` + general `Transpose` path bitwise; its backward pass had to be
    caught by gradient tests rather than assumed from the forward permutation. A final direct probe found the split's
    gradient values were right but its shape was the flattened `[B,T,H·d]`; the backward reshape now restores the
    source shape explicitly, and a regression test asserts it.
  - **One graph is split into weighted graphs.** `Trainer.Step` slices the batch into contiguous row ranges and
    runs each forward/backward graph independently. Each slice seeds with `slicePositions / batchPositions`, so the
    sum of slice gradients is the gradient of the batch's position-weighted mean; the returned loss is weighted
    the same way. Uneven final slices are covered by a test. Parameters keep null gradients when no slice used
    them, preserving the optimiser's "unused parameter" error. Slices merge in a fixed order, not worker-completion
    order, which is why loss, gradients and parameters agree with a serial step.
  - **Parallelism at one level only.** Each worker accumulates parameter gradients into private tensors through a
    thread-local gradient sink, then the trainer merges them in slice order with no locks. Matmul-level parallelism
    exists (`MaxDegreeOfParallelism`, `ParallelThreshold`) but defaults to 1: nested thread-pool work over many small
    matmuls was slower. Batch slices are also the right granularity because their rows are independent — there is
    only one merge point, not one synchronisation per matmul.
  - **Measured on this machine** (Release, .NET 11, AVX2, 8-lane vectors; `experiments/performance.cs`).
    Dot products: 3.8–4.5× over scalar. One-thread matmul: 5.2–7.0×, with shape-dependent gains:
    `[128,128]·[128,128]` 1.09 → 0.17 ms, `[2048,512]·[512,128]` 70.03 → 11.32 ms. Small matrices can get slower
    from overhead, so there is no universal "SIMD = N×" claim.
  - **End-to-end step, batch 16, forward + backward + AdamW.** Reference (826,433 parameters): **2,420.5 → 298.4 ms,
    8.1×, 846 → 6,864 tok/s**. Small (79,553): **148.5 → 39.2 ms, 3.8×, 6,897 → 26,154 tok/s**. One-row-per-worker
    is slightly slower (300.8 ms) than the automatic slice size and allocates more: 3,157.7 versus 2,460.5 MiB/step.
  - **Where the speedup goes.** SIMD alone on the reference model's serial graph is about 2.4×; batch-slice
    parallelism supplies the rest. The M9 "8.1×" number uses the same machine, model, synthetic batch and harness
    as the M7-column kernel (`UseSimd: false`, serial graph). An independent M7 worktree run at commit `8160fdf`
    measured 3,485.7 ms/step; M9 runs on the same machine measured about 0.3 s, so the conservative conclusion is
    the 8.1× same-harness comparison, not the larger cross-run ratio.
  - **Allocation audit — a measured trade-off, not a free lunch.** The serial reference step allocates 2,286.1 MiB,
    the automatic sliced step 2,460.5 MiB (BenchmarkDotNet: 4,578.48 → 4,927.07 MB per benchmark operation, which
    contains two steps plus setup). Splitting the graph duplicates per-step state and creates one private gradient
    tensor per parameter per worker, so time goes down while managed allocation goes up about 8 %. The one-row
    slice setting is the cautionary number: 3,157.7 MiB/step and a slower 300.8 ms. The educational choice is to
    keep the simpler deterministic partition rather than a lock-based shared-gradient accumulator.
  - **Benchmark suite.** `tests/LittleLM.Benchmarks` has vector kernels, the model's matmul shapes, and a full
    training step. `RecordedRunConfig` uses BenchmarkDotNet defaults; `--job short`/`--job dry` are for iteration
    (the latter does not produce meaningful numbers). The package is **BenchmarkDotNet 0.16.0-preview.2**, the one
    dev-only dependency of the milestone: 0.15.8 builds but its runtime version detection does not support .NET 11.
    The reference training benchmark intentionally uses real 826k-parameter models and is memory-hungry; all
    benchmarks are excluded from the ordinary test run.
  - **Observed on the real CLI.** Small-model training on Tiny Shakespeare runs at ≈ 18,500–20,900 tokens/s after warm-up
    (M7 measured 5,035), about 3.7–4.1× the old end-to-end CLI throughput, and 200 steps take ≈ 16 s end-to-end
    in Release including data loading and a final validation pass. The 200-step loss is 2.454, still below the bigram baseline; the optimisation changed speed,
    not the model's target. Generation is unchanged by M9 (still one whole-context forward per character); the
    KV cache is M10.

### M10 — Stretch goals (pick and choose) ✅
- Import a nanoGPT checkpoint (`.pt` → raw tensors) and sample from it.
- KV cache for faster generation (a direct consequence of the autoregressive loop).
- `BFloat16` / `Half` experiments for memory and throughput (.NET 11 has `BFloat16` in the base library) — not selected.
- Evaluation: perplexity on held-out text, and a comparison of sampling strategies.

**Delivered:** all three selected goals, with `evaluate`, `import` and `compare` commands, `experiments/m10.cs`,
`experiments/import-nanogpt.cs`, two explainers, and generation benchmarks. Mixed precision was not attempted:
the milestone already had enough interacting representation work (checkpoint compatibility, exact GELU,
bias-free parameters, cached inference), and half-precision training would need a separate numerical study.

- **KV cache — prefill once, decode one position, never silently change the text.** `Gpt.NewCache()` allocates one
  `[head, position, head_dim]` K and V array per block, owned by that exact `Gpt` instance. On an empty cache
  `ForwardCached` is prefill: it runs the normal causal pass and retains K/V. After that, a call takes exactly one
  token, adds its absolute position vector, computes just that position's Q/K/V, appends K/V and attends to all
  cached positions with one query. There is no mask in the decode kernel: every cached key is in the past.
  The kernel is hand-written for the non-square `[1,1,d] × [1,L,d]` case per head, so it allocates one score
  row per head rather than a full `[T,T]` attention matrix.
  The acceptance test compares prefill and every decode step against `Forward` on the same window within 2e-5,
  and compares generated text with the M8 loop under greedy and seeded sampling. A cache from another model,
  even one with the same config, is rejected: identical shapes do not imply identical weights.
- **Absolute positions are the boundary.** A full cache cannot slide: sliding changes the position of every
  surviving token and therefore every cached key/value. `ForwardCached` throws when full; before appending,
  `Generator` checks `cache.IsFull` and uses the M8 whole-window pass for subsequent characters. A
  rotary/relative position model could decode indefinitely; that would be a different architecture, not a cache
  fix. `GenerationReport` splits time and tokens into prefill, cached decode and whole-window fallback, so the
  CLI cannot hide the cost.
- **Measured speed, not a universal multiplier.** BenchmarkDotNet `GenerationBenchmarks` compares the same
  random model and greedy continuation. ShortRun, Release, .NET 11, i7-14700KF, no fallback (the runs fit in
  the context), milliseconds per whole generation:

  | Model | Tokens | M8 whole-window | M10 KV cache | Speedup | Allocated |
  |-------|--------|-----------------|--------------|---------|-----------|
  | Reference (826,433) | 16 | 61.785 | 6.441 | **9.59×** | 30,842 → 3,838 KB (12%) |
  | Reference (826,433) | 64 | 717.394 | 20.472 | **35.04×** | 355,821 → 11,708 KB (3%) |
  | Small (79,553) | 16 | 6.555 | 0.729 | **9.00×** | 5,994 → 867 KB (14%) |
  | Small (79,553) | 64 | 81.313 | 14.481 | **5.62×** | 72,261 → 12,984 KB (18%) |

  `experiments/m10.cs` measures the whole-life case on `littlelm.lm` (best of three): 58 characters inside the
  64-token context take **74.9 → 4.4 ms (17.0×), 774 → 13,154 chars/s**. For 200 characters the cache serves 58
  decode positions after a 6-token prefill but the remaining 141 use the fallback, so the run is **405.3 →
  336.0 ms (1.21×)**, not 17×. The lesson is exactly the one the report is designed to show: an inference
  optimisation has a regime where it applies, and the boundary must be measured.
- **nanoGPT import — a data reader, not a Python bridge.** `Interop/PickleReader.cs` implements the protocol
  2/3/4/5 opcodes needed by a modern `torch.save` ZIP: primitives, tuples/lists/dicts, memo, GLOBAL/STACK_GLOBAL,
  REDUCE/BUILD, persistent storage IDs, frames and byte arrays. It recognises `_rebuild_tensor_v2`,
  `_rebuild_parameter`, `OrderedDict`, `Namespace`, `Size`, dtype and device. Unknown globals become inert
  `PythonObject`s; there is no module import, no arbitrary callable, and no evaluation of pickle code.
  `NanoGptCheckpoint` reads `model_args` and `state_dict`, maps the tensors and validates shapes/strides before
  copying. PyTorch linear weights are `[out,in]` and LittleLM's `[in,out]`, so every linear matrix is transposed;
  nanoGPT's fused `[3d,d]` `c_attn` weight and `[3d]` bias are split into Q, K and V rows first. Embeddings are
  copied directly. `meta.pkl`'s `itos` supplies the character order and must match `vocab_size`; BPE entries that
  are not single characters are refused.
- **Import also forced representation work in the model.** `GeluKind` now selects GPT-2's tanh approximation or
  nanoGPT's exact `0.5·x·(1+erf(x/√2))`; the latter is composed from primitives so its derivative is checked
  numerically (D-050). `GptConfig.Bias` models nanoGPT's bias-free mode: fixed zero vectors still exist in the
  graph where convenient, but are not parameters, and `ExpectedParameterCount` accounts for them (D-051).
  Checkpoints are format **v3**, carrying the GELU kind and bias flag; v2 files remain loadable and default to
  tanh-GELU plus biases. A real v2 compatibility regression found during M10 testing was fixed and now has a
  byte-level round-trip test. The imported head is a separate LittleLM matrix copied from nanoGPT's tied token
  embedding, which preserves logits while leaving LittleLM's parameter formula intact (D-052).
- **Real checkpoint acceptance.** `LuckyLuke007/nanogpt-shakespeare` (`ckpt.pt` + `meta.pkl`) imports as vocab
  65, context 64, width 128, 4 layers, 4 heads, d_ff 512, exact GELU, no bias: **812,416 parameters**, 28 tensors,
  3.1 MB after saving. After `ROMEO:` the top prediction is a newline (logit 10.25); the save/load round trip is
  logit-for-logit identical. On Tiny Shakespeare's held-out split it scores **loss 1.8589, perplexity 6.416,
  top-1 44.42%**. The importer tests also synthesise tiny biased and bias-free torch ZIPs, so CI does not depend
  on the external fixture.
- **Evaluation matches training's held-out number.** `Evaluator.Evaluate` walks the same fixed
  `DataLoader.ValidationBatches()` as `Trainer.Validate`, weights each batch's mean loss by its positions, and
  adds perplexity `exp(loss)` and top-1 accuracy. A test asserts equality with `Validate` to 1e-6; another
  builds a model whose logits are certainly class 0 and checks loss ≈ 0, perplexity 1 and accuracy 1.
  `evaluate` refuses a corpus containing a character outside the checkpoint's own vocabulary, and rejects
  malformed/empty batches rather than reporting NaN. `SamplingComparison` gives every strategy the same seed,
  reports distinct tokens/bigrams and a repeated-bigram fraction, and can run both cache paths to prove the
  text is unchanged.
- **Observed evaluation on real checkpoints.** On the same 111,488 held-out positions: the small
  `littlelm.lm` scores **2.0641 / 7.878 / 39.56%**, `littlelm.reference.lm` scores **1.8308 / 6.239 / 45.71%**
  (loss / perplexity / top-1), and the imported nanoGPT model scores **1.8589 / 6.416 / 44.42%**. These are
  numbers from the current checkpoints, not new training runs.
- **Tests and remaining limits.** 317 tests are green. The cache suite covers prefill/decode equivalence,
  reset/reuse, wrong owner, wrong shapes/counts, training mode, full-cache rejection, seeded generation and the
  fallback. The import suite covers real-checkpoint smoke, synthetic biased/bias-free imports, exact GELU
  gradients, vocabulary mismatch and checkpoint v3 round trips; the existing Trainer tests now cover v2 as
  well. Known limits: cache is batch 1 only, prompt must be non-empty, non-contiguous tensors and out-of-band
  pickle buffers are unsupported, and only character-level nanoGPT metadata is accepted. Evaluation scores the
  corpus's final 10% with the same split convention as training; it is not a new held-out benchmark.

---

## 6. Implementation design in C#

### 6.1 Solution layout

```
LittleLM.slnx                     # solution (XML format; .NET 11 and Visual Studio 2026 default)
Directory.Build.props             # shared settings: net11.0, C# latest, nullable, warnings as errors
global.json                       # pins the .NET 11 SDK and the Microsoft.Testing.Platform test runner
src/LittleLM.Core/                # the library: everything educational
  Autograd/     Tensor.Autograd.cs, GradMode.cs, Functions.cs
  Layers/       ILayer.cs, Init.cs, Linear.cs, Mlp.cs, Embedding.cs, Attention.cs, LayerNorm.cs, TransformerBlock.cs
  Text/         Tokenizer.cs, Sampler.cs (a distribution from logits, a draw), Generator.cs (the loop)
  Model/        Gpt.cs, GptConfig.cs, GeluKind.cs, KvCache.cs (M10)
  Training/     Losses.cs, Train.cs, Optimizer.cs (Sgd, AdamW), LRSchedule.cs, DataLoader.cs (Batch, Baselines),
                 Trainer.cs, Checkpoint.cs, Evaluation.cs (M10)
  Interop/      PickleReader.cs, NanoGptCheckpoint.cs (M10; no Python)
  (Tensor.cs, TensorMath.cs, Format.cs, VectorMath.cs sit at the root of the project)
src/LittleLM.Cli/                 # inspect, train, sample (M6–M8), evaluate, import, compare (M10)
tests/LittleLM.Tests/             # xUnit v3; one test class per component, plus GradCheckTests
tests/LittleLM.Benchmarks/        # BenchmarkDotNet (M9, dev-only), training + generation benchmarks
experiments/                      # single-file apps: dotnet run experiments/xxx.cs
  performance.cs                  # M9 before/after measurements (Release)
  m10.cs, import-nanogpt.cs       # M10 cache/evaluation and import walkthroughs
docs/DESIGN.md
  docs/diagrams/  explainer SVGs, one per concept (listed in the README)
data/                             # corpora (Tiny Shakespeare)
```

As built: the tensor files are flat in `LittleLM.Core/` (`Tensor.cs`, `TensorMath.cs`, `Format.cs`, `VectorMath.cs`)
rather than in a `Tensors/` folder — four files did not need a folder of their own. M9 adds a benchmark executable
under `tests/`; it is part of the solution but deliberately not part of `dotnet test`.

### 6.2 The `Tensor` type

A tensor is **a flat `float[]` plus an `int[]` shape**, interpreted in row-major order. No strides object, no
views, no broadcasting in the beginning — explicit shapes are easier to reason about and easier to debug.

```csharp
public sealed class Tensor
{
    public ReadOnlySpan<int> Shape { get; }
    public float[] Data { get; }              // row-major, Length == product(Shape)
    public int Length { get; }                // product(Shape)

    public Tensor(params int[] shape) { … }    // zero-initialised
    public Tensor(int[] shape, float[] data) { … } // validates product(shape) == data.Length

    public float this[params int[] indices] { get; set; }   // row-major index computation
    public Tensor Reshape(params int[] shape);              // same storage, new shape (a view)
    // TensorMath.Transpose(t), TensorMath.MatMul(a, b), TensorMath.AddToRows(x, bias), TensorMath.Softmax(x)
}
```

As built (M1): see `src/LittleLM.Core/Tensor.cs` and `TensorMath.cs`. Differences from the sketch above: `Data` is
get-only, reductions return shape `[1]` instead of a scalar (D-012), there are no negative axes (D-013), and
`Reshape` shares storage with its source (documented and tested).

Design notes:

- **Row-major** means the last index varies fastest: `A[i, j] = Data[i * cols + j]`. This matches C#'s natural
  `for`-loop order, which matters for cache locality (§6.5).
- **Shapes are validated** at every operation; a shape mismatch is a `ShaderException`-style hard error (an
  exception with both shapes in the message), never a silent broadcast. When we *do* need broadcasting (adding a
  bias vector to every row of a matrix), it is written as an explicit, named operation so the reader sees it.
- **Why not `System.Numerics.Tensors`?** It is a perfectly good library, but it is a NuGet package (not in the shared
  framework), its .NET 11 release changed shape-alignment semantics, and — most importantly — the point of M1 is to
  *build* the tensor. We keep the door open to swap in `TensorPrimitives` kernels later (D-005).

### 6.3 Autograd

We use **reverse-mode automatic differentiation with a tape of closures**, in the spirit of Karpathy's micrograd:
each output tensor remembers its inputs and a closure that, given `∂L/∂output`, adds its contribution to `∂L/∂input`.

```csharp
public sealed partial class Tensor
{
    public bool RequiresGrad { get; }              // on for parameters (RequireGrad()) and every result computed from them
    public Tensor? Grad { get; }                   // ∂L/∂this, same shape as Data; filled by Backward()
    private List<Tensor>? _parents;                // the inputs this tensor was computed from (those that require grad)
    private Action? _backward;                     // reads Grad and adds each input's share to the input's Grad

    public void Backward();                        // seeds Grad with 1 and calls every _backward in reverse topological order
    public void ZeroGrad();                        // clears Grad (an optimiser calls this after each update)
    public Tensor Detach();                        // same values, no history
}

// Inside an operation (here: elementwise multiplication):
var result = new Tensor(_shape); /* … forward loop … */
return Tensor.Track(result, [a, b], static (self, x, y) =>
{
    x.AddGrad(self.Grad! * y);                     // ∂(ab)/∂a = b
    y.AddGrad(self.Grad! * x);                     // ∂(ab)/∂b = a
});
```

As built (M2), in `Autograd/Tensor.Autograd.cs`: `Track` does nothing and allocates nothing when grad
recording is off or no input requires grad. `Backward()` runs under `NoGrad` so that backward passes may
reuse the forward operations (the matmul gradient *is* a matmul). It clears the gradients of intermediate
nodes first and lets leaves accumulate, exactly like PyTorch (D-016). The topological walk is iterative,
so a 20,000-operation chain cannot overflow the stack (tested).

The gradient rules we need are all implemented and verified by `GradientCheckTests`: add/sub (pass-through,
negated), mul (swap), div (quotient rule), matmul (`dA = dC·Bᵀ`, `dB = Aᵀ·dC`, in every batch/shared
combination), transpose (transpose), reshape (reshape), sum/mean (expand along the axis), bias add
(sum over rows), relu (mask), tanh (`1 − y²`), exp (`y`), log (`1/x`), gelu (composed from the previous
ones), softmax (`p·(g − Σg·p)`), cross-entropy (`(p − onehot)/N`), layer-norm (the two-term formula),
the embedding gather (scatter-add into the table, M4), the axis-swapping transpose (swap again, M5) and the
causal mask (zero gradient above the diagonal, M5). Attention (M5) added no new derivative rule: it is a
composition of the ones above.

### 6.4 Numerics

- **Precision:** `float` (32-bit) throughout. Half precision is a stretch goal (M10).
- **Softmax stability:** always subtract the row maximum before exponentiating; otherwise `exp(1000)` is `∞`.
- **Attention scores:** divided by `√d_head` so that the scores stay O(1) whatever the head width; masked positions are
  set to `−∞`, never to a large finite negative constant, so that their weight is exactly 0 (D-025).
- **Layer norm:** ε = 1e-5 inside the square root, as in the reference implementations.
- **Initialisation:** weights ~ `Normal(0, 0.02)` for embeddings and linear layers (GPT-2 convention), scaled by
  `1/√(2·n_layers)` on residual projections (the attention output projection and the MLP output); biases zero,
  layer-norm scale 1 and shift 0. Bad initialisation is the most common reason a tiny model fails to train, and we
  test for its consequence (M3, M6: fresh blocks barely change the stream). The MLP layers inside a block use the same
  0.02 rather than the Kaiming default of M3's standalone `Mlp`: the block's layer norm fixes the input scale.
- **Reproducibility:** all randomness flows through one seeded `System.Random`; a fixed seed gives identical runs on the same machine.
- **Non-finite guards:** `Trainer` checks for `NaN`/`∞` in the loss every step and fails loudly with the step number.

### 6.5 Performance (M9)

- **Loops in memory order.** Row-major access with the innermost loop over the last dimension is the single
  biggest win in naive code. M7's `i-k-j` order is retained; only its innermost update is vectorised.
- **SIMD.** `System.Numerics.Vector<float>` (in the base library; 8 lanes per op on this machine) is used for
  `destination += factor · source` inside `MatMul` and for dot products. Four accumulators reduce serial
  dependencies; scalar tails handle arbitrary lengths, and scalar references stay available for verification.
- **Allocations.** We measure with `GC.GetTotalAllocatedBytes` and BenchmarkDotNet's `MemoryDiagnoser`.
  The audit showed graph tape dominates; splitting the batch into private graphs buys time with about 8% more
  managed allocation, so "reuse all buffers" was not allowed to become a false claim. Small matrices and tiny
  batches remain serial because thread-pool overhead is real.
- **Parallelism.** `Parallel.For` over independent batch slices, each with a private gradient sink, is
  deterministic because merge order is the slice order. Matmul row parallelism is available but off by default:
  composing two levels of parallelism was slower, not faster.
- **Numerical compatibility.** Optimisations preserve values within a tolerance, not bit-for-bit equality.
  Exact permutations (head layout, row-parallel scheduling) are tested for bit equality.
- **Measurement first.** The BenchmarkDotNet project and `experiments/performance.cs` record before/after
  numbers. An optimisation without a number is an anecdote; a speedup without a shape, model and build named is
  an incomplete number.

### 6.6 Testing strategy

- **Shape tests** for every operation, including error cases.
- **Numerical gradient checks**: for every op, compare the autograd gradient with the central-difference estimate
  `(L(θ+h) − L(θ−h)) / 2h` for *every* element of every input; with `h = 1e-2` require an absolute error below
2e-3 on values of order 1 (D-017 explains why float32 does not allow the 1e-4 first written here).
- **Hand-computed examples**: each layer is tested against numbers worked out on paper (and recorded in the test).
  They are not redundant with the gradient checks: a numerical check only proves that the *backward pass matches the
  forward pass*. A wrong forward pass with a consistent backward pass passes every gradient check (M5's first causal
  mask hid everything but key 0 and did exactly that). The arithmetic itself goes wrong about as often as the code
  does — three times so far — so the computation is written *in* the test where it can be audited.
- **Parameter-level gradient checks**: `GradientCheck.Check(layer, x)` perturbs every parameter of a layer, not only its
  input. A bias that was never added, or a projection the gradient never reaches, shows up here and nowhere else.
- **Behavioural tests**: "XOR cannot be learned without a non-linearity", "attention with a causal mask cannot see
  the future", "no positional embedding ⇒ order invariance" — tests that encode the *concepts* of §2.
- **End-to-end smoke tests**: overfit one batch; train for 200 steps and assert the loss on *held-out* text fell
  below a count-based baseline (`TrainerTests`), on a deterministic synthetic corpus so the test needs no download.
- **Read the printed numbers, not only the assertions.** Five hand computations in M7's tests were wrong before they were
  right (the code was right each time) and two real defects — a data loader that
  accepted a corpus too short for a window, and a throughput that fell on every log line — were found by looking
  at a log, not by a test. A number that drifts in a direction it should not is a bug until explained.

### 6.7 C# 15 / .NET 11 features we will use (and why)

.NET 11 is the current LTS release; C# 15 is its default language version. We use language features only when they
make the educational code *clearer*, never for their own sake:

| Feature | Use |
|---------|-----|
| `Span<T>` / `ReadOnlySpan<T>` | Zero-copy slices of tensor data in inner loops. |
| `Vector<T>` SIMD | Fast dot products in M9. |
| Collection expressions `[1, 2, 3]` | Readable shape literals (`new Tensor([2, 3])`). |
| Primary constructors | `Linear(int in, int out)` without boilerplate. |
| `readonly record struct` for `Shape` | Cheap, immutable shape values. |
| `readonly record struct` with default values (`SamplingOptions(Temperature = 1f, …)`) | Named arguments read as the knob they are: `new SamplingOptions(TopK: 1)`. Pitfall recorded in M8: without an explicit parameterless constructor `new SamplingOptions()` is `default` — every knob 0 — not the primary constructor's defaults. |
| File-based apps (`dotnet run x.cs`, `#:project` directive) | Single-file experiments that need no project of their own but can reference `LittleLM.Core` (used in `experiments/`). |
| `Random` generic APIs (`NextSingle`, `NextInteger`) | Seeded, reproducible initialisation. |

Features we deliberately avoid: reflection-heavy "clever" code, dynamic, and anything that hides the math.

---

## 7. Decisions log

Short, dated decisions with their rationale. Changed decisions are recorded, not erased.

| ID | Decision | Rationale | Alternatives considered |
|----|----------|-----------|-------------------------|
| D-001 | .NET 11 / C# 15, no ML libraries | Current LTS; everything readable; zero dependency risk | TorchSharp, ML.NET — hide the very things we want to learn |
| D-002 | `float` (32-bit) precision | Simplicity; CPU-friendly; sufficient for 0.8M parameters | `double` (slower, unnecessary), `Half`/`BFloat16` (M10 stretch) |
| D-003 | Own minimal `Tensor` (flat array + shape), row-major, explicit shapes | M1's whole point is to build it; explicit shapes catch bugs | `System.Numerics.Tensors` package — out of scope for learning; may borrow kernels later |
| D-004 | Reverse-mode autograd with closures (micrograd style) | Mirrors how backprop is taught; composes verified ops; gradient-checkable | Hand-written backward per layer — error-prone for attention; deferred to M9 as an optimisation exercise |
| D-005 | `Vector<float>` from the base library for SIMD; no `TensorPrimitives` dependency | `TensorPrimitives` is only in a NuGet package; `Vector<T>` is in-box and sufficient | `System.Numerics.Tensors` 11.0.0 package (also changed shape alignment semantics in .NET 11) |
| D-006 | xUnit v3 + numerical gradient checks | Standard, fast, good .NET 11 template support | NUnit, MSTest |
| D-007 | Character-level tokenisation, Tiny Shakespeare corpus | Smallest vocabulary (65), trivial tokenizer, trains in minutes | BPE (more realistic, but a distraction until M10) |
| D-008 | Dropout = 0 for the first training runs | Clarity: one fewer moving part while debugging | 0.1 as in GPT-2 — discussed in M7, not adopted (D-036) |
| D-009 | `.slnx` solution format | Default of the .NET 11 SDK; readable XML; supported by Visual Studio 2026 | Classic `.sln` (`dotnet new sln --format sln`) — only if an older tool needs it |
| D-010 | Warnings as errors (`Directory.Build.props`) | Educational code should be exemplary; analyzers caught a real bug on day one (CA2014) | Default (warnings ignored) — too easy to let rot in |
| D-011 | One tiny real primitive in Core at M0 (`VectorMath.Dot`) instead of an empty library | The test project needs a real anchor; the dot product is the primitive everything else builds on | A placeholder type — would be deleted anyway |
| D-012 | `Tensor` has no rank-0 tensors: reductions over everything return shape `[1]` | Keeps indexing and stride code free of special cases; a scalar is a length-1 tensor | Rank-0 scalars — more faithful to NumPy, more edge cases to explain |
| D-013 | Negative axes are errors, never "count from the end" | A silent `Sum(-2)` == `Sum()` bug in the first draft; explicit is better | NumPy-style negative indexing — convenient, but one more thing to misread |
| D-014 | Matmul allows a batched operand times one shared 2-D matrix, nothing else implicit | It is the exact shape of every linear layer (`[B,T,d]·[d,d']`); anything more is broadcasting | Full NumPy broadcasting — out of scope, hides shape bugs |
| D-015 | `GradMode` stores "disabled", not "enabled" | An `AsyncLocal<T>` only has its initialiser's value in the execution context that ran the initialiser; an "enabled by default" flag read as `false` on the test runner's threads and silently switched off all gradient recording | A plain static `bool` — would not flow across `await` |
| D-016 | `Backward()` clears gradients of intermediate nodes, leaves accumulate until `ZeroGrad()` | Second pass must reproduce the first; parameters need accumulation across micro-batches later. Same semantics as PyTorch | Always accumulate everywhere — a second `Backward()` doubled the leaf gradient (caught by a test) |
| D-017 | Gradient checks: `h = 1e-2`, absolute tolerance 2e-3, in float32 | Rounding error ≈ ε/h ≈ 1e-5 and truncation ≈ h² ≈ 1e-5 bound what float32 central differences can show; a wrong derivative is off by ~100%, so this still catches every real bug | The 1e-4 relative tolerance first written down — not achievable in float32 |
| D-018 | GELU in its tanh form by default, composed from tracked primitives | GPT-2 uses the tanh form; composing it means its derivative comes from the chain rule with no hand-derived formula. M10 adds the exact erf form as a separate `GeluKind` for nanoGPT imports (D-050); .NET still has no `erf`, so it uses an explicitly documented approximation with its own derivative | One activation for both model families (wrong); an erf approximation with a hand-written derivative for all models |
| D-019 | `Reshape` is a gradient-tracked view | Otherwise a reshape in the middle of a graph silently cuts the gradient (attention needs reshapes in M5) | Untracked view, as first written in M1 |
| D-020 | Layers are objects: `ILayer.Forward(x)` + `Parameters()`; loss functions return a shape-[1] tensor; `Train.Step` is the single forward→loss→backward→update loop | One convention for every layer to come; the optimiser only needs a list of tensors; the loss being a tensor keeps `Backward()` uniform | A `Module` base class with reflection-based parameter discovery — more magic than an educational project wants |
| D-021 | `IParameterized` (has parameters) is distinct from `ILayer` (takes a `Tensor`); embeddings are `IParameterized` with an integer-index `Forward` | Token IDs are integers; pretending they are floats would be a lie at the type level. `ParameterCount`, optimisers and `ZeroGrad` work on either | Encode IDs as a float tensor and keep one interface |
| D-022 | Positions are explained by permutation equivariance, not by "the model sees order" | Without positions outputs are identical across slots (exact); with positions a token's vector depends on its slot. A symmetric readout (mean) is order-blind either way — only reading specific slots (attention) uses positions. First-draft test "saw order" only through float rounding | Keep the simpler but false claim |
| D-023 | A general transpose `Transpose(t, axisA, axisB)` that swaps any two axes and copies | Attention must turn `[B, H, T, d]` keys into `[B, H, d, T]` and fold heads back; with strides this is a 20-line loop and its derivative is "swap again". A dense copy, not a view: every later loop stays a plain row-major one | Loop over batches calling the 2-D transpose; a hidden `transposeB` flag inside `MatMul` (fast, but it hides the shape change that is the point of the lesson) |
| D-024 | Attention requires a batch dimension: `[B, T, d_model]` in, `[B, T, d_model]` out, weights `[B, H, T, T]` | Every tensor in the GPT we are building is `[batch, …]`; one mandatory axis is one less code path to explain and test. `Linear` keeps accepting `[n, d]` for single examples | Treat `[T, d]` as a batch of 1 implicitly — implicit shape magic is what D-003 rules out |
| D-025 | The causal mask is an explicit operation, `ApplyCausalMask`, that *replaces* future scores with −∞ | `exp(−∞) = 0` exactly, whatever the scale of the scores; the operation's derivative is 0 for masked entries. Written as the design's "scores + causal mask", but replacing rather than adding, so no `−∞ + x` arithmetic and no `[B, H, T, T]` mask tensor to broadcast | A large finite constant (`−1e9`, as in some implementations — a magic number relative to the score scale); a general masked softmax with a boolean mask (needs broadcasting, D-003) |
| D-026 | The "copy the previous token" test uses random sequences over a 6-symbol alphabet and embeddings initialised at std 0.5 | The test is about the mechanism, not the corpus: iid tokens remove the shortcut by which a per-position path could guess the previous token from the current one, and a 1-layer plain-SGD model has no LayerNorm for which GPT-2's 0.02 is tuned (revisited in M6–M7). Eight seeds, 300 steps: loss < 0.01, accuracy 100 % | Train it on Shakespeare (the experiment does: 100 % in 1500 steps, but 20× slower in a test); std 0.02 "because GPT-2 does" without being able to say why |
| D-027 | Attention layers are stateless: `ForwardWithWeights` returns an `AttentionOutput` record (output + weights) instead of remembering "last weights" | The weights are the softmax output that the forward pass computed anyway — returning them is free; a field on the layer would keep the last graph alive and make the layer depend on its history | A `LastAttentionWeights` property |
| D-028 | `GradientCheck.Check(ILayer, x)` checks every *parameter* of a layer, in addition to its inputs | Verifies the wiring (every bias added, every projection reached) rather than only the derivative rules | Checking inputs only, as in M2–M4 |
| D-029 | The model uses GPT-2's initialisation: `Normal(0, 0.02)` everywhere, residual projections scaled by `1/√(2·n_layers)`; layer norms start at scale 1, shift 0 | A deep stack must start close to the identity; scaled-down residual writes keep the stream's variance from growing with depth. Standalone layers keep Xavier/Kaiming defaults (D-020): they have no layer norm in front of them | Xavier/Kaiming everywhere — tuned for tanh/ReLU without normalisation; "small random numbers" |
| D-030 | The gradient-check tolerance can be raised per call, with the reason written at the call site | The default `h = 1e-2` assumes parameters of order 1; the model's 0.02-scale weights make it a 50 % perturbation, and the truncation error grows with composition depth. One scalar in 237 exceeded 2e-3 by 20 % — a wrong derivative is off by far more | Smaller `h` everywhere (float32 rounding error grows as ε/h); raising the default tolerance |
| D-031 | AdamW is the optimiser for the model: β₁ 0.9, β₂ 0.95, ε 1e-8, weight decay 0.1 applied only to tensors of rank ≥ 2 | Adam's step is roughly `lr` per parameter whatever the gradient's scale, so embeddings, matrices, biases and layer norms train at one rate (measured: SGD's best learning rate is 2.77 held-out after 150 steps, AdamW's 2.61; a larger SGD rate diverges). β₂ = 0.95 is the GPT convention: a shorter memory of the squared gradient is more stable on a changing loss landscape. Decoupled decay (Loshchilov & Hutter) does not go through Adam's normalisation, so the regularisation does not depend on the gradient's history; biases and layer norms are not decayed (GPT-2, nanoGPT) | Plain SGD (M3) — kept for the experiments; L2 regularisation inside Adam; decaying every tensor |
| D-032 | Learning-rate schedule: linear warm-up over 100 steps to a peak of 3e-3, then cosine decay to a tenth of the peak; the first step uses `peak/100`, never 0 | At step 0 the model is random and Adam's moment estimates are empty; warm-up fills them before the full rate arrives, and decay lets the last steps settle instead of oscillating. Measured, not tuned: with 3e-3 the loss falls smoothly; the trainer throws on an infinite loss at the first step where the rate is too high. nanoGPT's schedule, with a floor so that the last steps still move | A constant rate (what M3–M6 used); decay to exactly 0 (the final steps would then change nothing) |
| D-033 | `GptConfig.Small` — context 64, d_model 64, 2 layers, 4 heads, d_ff 128, 79,553 parameters — is the default of `train` until M9 | A step on the reference configuration costs ≈ 2.2 s with plain loops, so the acceptance run of ~2–5k steps would take hours before optimisation; the small model reaches the same conclusions in a tenth of the time (0.54 s per step of 1,024 positions in a Debug build, 0.2 s in Release). `--reference` selects §3.2's table | Training the reference model as first planned; making the kernels faster first (that is M9's job, and it needs a baseline to measure against) |
| D-034 | Batches are random windows of `context + 1` tokens drawn with replacement from the *training* text; targets are the window shifted by one; the held-out loss is measured on a fixed tiling of the validation text, weighted by positions | Every position of a window is a prediction, so one 65-token window is 64 training examples; random windows decorrelate successive steps. The split is the first 90 % / last 10 % of the corpus, not a random shuffle: a shuffled split would let the model train on the text right next to what it is measured on. A fixed validation set makes successive losses comparable; position weighting makes the last, smaller batch count correctly | Sequential (epoch) batches — one pass is 1,000 steps and the last windows of an epoch are always the last seen; a random 90/10 split of windows |
| D-035 | A checkpoint is the configuration (7 int32/float32) followed by every parameter as raw little-endian float32, behind a 4-byte magic and a version; no optimiser state, no tokeniser | 4 bytes per number and nothing else: a 318 KB file that any reader of little-endian floats can load, including a script importing a checkpoint from another framework (M10). The tokeniser is rebuilt from the corpus deterministically, so it does not need storing. Optimiser state is deliberately left out: resuming a run mid-schedule is not a goal | JSON; a `.bin`-per-tensor layout; storing Adam's moments (triples the file for a feature nobody needs yet) |
| D-036 | Dropout stays at 0 (D-008 revisited): it was discussed in M7 and not implemented | Dropout is a regulariser, and the signal for it is a training loss that keeps falling while the held-out loss rises. After 600 steps the small model is at 2.17 on training text and 2.21 on held-out text — no gap to close. The rule is kept: when the gap appears (a larger model, more steps), dropout is added with a measurement before and after | 0.1 as in GPT-2 — "because GPT-2 does it", without a symptom to treat |
| D-037 | The training loop fails loudly: `Trainer.Step` throws with the step number on a non-finite loss; `Optimizer.Step` throws on a parameter without a gradient; `Trainer` refuses an optimiser that does not hold exactly the model's parameters | A NaN loss logged for a thousand steps looks like a learning-rate problem and wastes an hour; an unused parameter or a missing `ZeroGrad` is a wiring bug, not noise. The checks cost nothing per step, and both failure modes appeared during M7: an infinite loss at lr 10, and a test whose gradient accumulated because it forgot `ZeroGrad` | Logging `NaN` and continuing; skipping parameters without a gradient silently |
| D-038 | A checkpoint (format version 2) carries the vocabulary: the characters in ID order, 2 bytes each, between the configuration and the parameters; version-1 files are refused with a message that says to retrain | M7 stored no tokenizer because the same corpus always rebuilds the same IDs — but `sample` must decode without the corpus, and a model whose IDs cannot be looked up is useless. 134 bytes for Shakespeare against a dependency on a 1 MB download at generation time | Rebuilding the tokenizer from `--data` at sampling time (works, but couples generating to the training corpus); storing the whole corpus in the file |
| D-039 | Sampling applies temperature, then top-k, then the softmax, then the nucleus; the nucleus is the *smallest* set of most likely tokens whose probability reaches `p`; `temperature ≤ 0` (and top-k 1) is greedy; ties at a cut go to the lower index | A logit cut before the softmax is a probability cut (the softmax is monotone) and skips exponentials for tokens about to be dropped; the nucleus needs probabilities, so it must follow. nanoGPT keeps a token when the probability *before* it exceeds `p`, which can leave the nucleus one token larger than "the smallest set that reaches p"; ours is the definition in the literature and is never empty. Breaking ties by index keeps "greedy is deterministic" true even for a model that cannot decide | Applying top-k after the softmax (same result, more work); nanoGPT's off-by-one nucleus; a temperature of exactly 0 as a shortcut only — kept, since `T → 0` and `T = 0` must agree |
| D-040 | Generation recomputes the model on the whole context window for every token — `Generator` is a static loop over `Gpt.Forward`, not a cache inside the model | The clearest possible picture of the autoregressive loop from design §4.2: one pass, one prediction, append, repeat, with nothing hidden in a layer's state. It costs a pass over 64 positions per token instead of 1; a KV cache is the M10 exercise that changes exactly that and nothing else | A KV cache now (hides the loop the milestone exists to teach); batched generation (irrelevant for one text) |
| D-041 | Keep the scalar M7 matmul as `MatMulNaive`; make the normal `MatMul` use an `i-k-j` SIMD AXPY kernel, with `MatMulOptions(UseSimd, MaxDegreeOfParallelism, ParallelThreshold)` for explicit control | The old kernel is the baseline for both tests and benchmarks; a single switch lets a reader see the difference without maintaining a parallel implementation of every layer. SIMD changes accumulation order, so agreement is specified by tolerance, not bit-identity | Delete the naive kernel after testing; require bit-identical floats (impossible for reassociated sums); one hard-coded production path |
| D-042 | Parallelise a training step over contiguous batch slices, not inside every matmul | Batch rows are independent and meet only at parameter gradients; one graph per slice gives one merge point per step. Per-matmul thread-pool calls are many, small and nested, and measured slower | `Parallel.For` inside every matmul (available but off by default); one shared gradient tensor with locks (non-deterministic and contended) |
| D-043 | Give each batch slice a private gradient sink, merge touched parameters in slice order, and weight each slice's loss/seed by its share of positions | Independent slices reproduce the batch-mean gradient; fixed merge order makes the step deterministic; preserving touchedness keeps the optimizer's missing-gradient diagnostic alive | Merge in completion order (non-deterministic); always create zero gradients for unused parameters (silently accepts broken wiring); average slice losses without position weighting |
| D-044 | Use portable `Vector<float>` with scalar tails and reference loops, not hardware-specific intrinsics or a tensor package | The base class library supplies 8-lane vectors on this machine, the code remains readable and portable, and a scalar oracle stays executable alongside the fast path | `System.Numerics.Tensors` / `TensorPrimitives` package (hides the kernel); AVX2 intrinsics (faster only on one ISA, too much noise for the lesson) |
| D-045 | BenchmarkDotNet 0.16.0-preview.2 is the sole M9 dev-only dependency, isolated in `tests/LittleLM.Benchmarks` | The release line that recognises the .NET 11 runtime is required; the package must not leak into Core or the CLI. The project is in the solution but not in `dotnet test` | 0.15.8 (fails at runtime on .NET 11: `GetRuntimeVersion not implemented for NotRecognized`); a hand-rolled stopwatch harness alone (kept as `experiments/performance.cs` for teaching, but weaker statistics) |
| D-046 | Generation is prefill + one-position cached decode by default, with the M8 whole-window loop retained as an executable reference (`--no-kv-cache`) | Prefill computes the prompt once; every later token needs only its own Q/K/V plus the cached K/V, which is the whole point of the milestone. Keeping the old path makes the equivalence and the speed measurable, and gives an inference path when the cache cannot be used | A cache hidden inside `Gpt.Forward` (makes training stateful); always whole-window (M8's cost); only a cache with no reference (unverifiable) |
| D-047 | A full cache falls back to whole-window passes; it is never slid | LittleLM has learned absolute position embeddings, so shifting the window re-positions every survivor and invalidates every cached K/V. Sliding silently would return different text from `Gpt.Forward`; refusing to append is safer and the report exposes the cost | Sliding K/V without recomputing (wrong under absolute positions); pretending the cache is valid at the boundary; switching to rotary positions inside this milestone |
| D-048 | A cache belongs to the exact `Gpt` instance that created it | Two models with the same config still have different weights, hence different keys and values. A shape-only check is insufficient | Config-only compatibility (the first M10 design); storing weights or a version number inside the cache (more state to get wrong) |
| D-049 | nanoGPT import reads the data-oriented pickle subset directly in C# and never executes Python or pickle code | The importer must work with no Python/.NET ML dependency; a restricted opcode reader and explicitly recognised builders keep a checkpoint from running arbitrary code. Tensor shape/stride/vocabulary are validated before copying | A Python export step (a dependency and an extra artefact); TorchSharp/pickle packages (hide the format and violate the zero-runtime-dependency rule); trusting shapes from the file |
| D-050 | `GeluKind` selects tanh-approximate or exact erf GELU, per checkpoint | nanoGPT uses `torch.nn.GELU()`'s erf form; evaluating those weights with GPT-2's tanh approximation changes every activation. Composing the exact form from primitives keeps the derivative checkable | Always tanh (wrong predictions); a hard-coded erf approximation with a hand-written derivative; silently using one activation for both |
| D-051 | `GptConfig.Bias` controls trainable biases; bias-free models keep fixed zero vectors | nanoGPT's `bias=False` checkpoint has no bias tensors, but zero vectors keep the forward path uniform and make the parameter formula explicit. Keeping them out of `Parameters()` prevents AdamW from updating non-existent tensors | Separate code paths for biased/bias-free layers; representing absent biases as trainable zeros (wrong parameter count and weight decay) |
| D-052 | Checkpoint format v3 stores GELU kind and bias; v2 loads as tanh + biases | These two settings change the meaning of the weights, so they must travel with them. The original v2 semantics are exactly tanh and biases, which makes backward compatibility unambiguous | A new magic/breaking all old files; putting metadata only in the model config; converting old weights (unnecessary) |
| D-053 | `Evaluator` uses `DataLoader.ValidationBatches()` and position weighting, exactly like `Trainer.Validate` | A held-out number must be comparable to the number training printed; perplexity is `exp` of that same mean, not a differently weighted metric | A fresh random validation split for the CLI (different number, not comparable); averaging batch means unweighted (last smaller batch counts too much) |
| D-054 | Sampling comparisons share one seed and report simple diversity statistics, but do not call repetition a quality score | The seed isolates the strategy as the variable; distinct tokens and repeated bigrams make the visible difference measurable without pretending to be human judgement | Different random streams per strategy (confounded); only one example per strategy; a learned/perceptual quality metric (out of scope) |

---

## 8. Glossary

| Term | Meaning |
|------|---------|
| **Activation** | A non-linear function applied to a neuron's weighted sum (ReLU, GELU). |
| **AdamW** | Adam (a step from running averages of the gradient and its square) with decoupled weight decay; the optimiser GPT-2 and nanoGPT train with (M7). |
| **Autograd** | Automatic differentiation; here: a recorded computation graph walked backwards to compute gradients. |
| **Autoregressive** | Generating one token at a time, each step conditioned on everything generated so far. |
| **Backpropagation** | The chain rule applied in reverse order through the computation graph to obtain gradients. |
| **Bias** | A per-neuron learned offset added to the weighted sum. |
| **Batch** | The examples one optimiser step is taken on: here 16 random windows of `context + 1` characters, each contributing `context` predictions. |
| **Baseline** | A cheap reference a trained model must beat: here the loss of predicting a character from its overall frequency (unigram) or from its predecessor (bigram). |
| **Causal mask** | Attention mask that forbids looking at future positions. |
| **Checkpoint** | A saved model: its configuration, GELU/bias conventions, vocabulary and every parameter as raw floats (`Checkpoint.Save` / `Load`). |
| **KV cache** | The per-layer key/value vectors already computed for the generation window. Prefill stores the prompt's; each decode step appends one and attends to all of them. |
| **Perplexity** | `e^loss`: how many equally likely symbols the model is as uncertain between. A loss of 2.06 is about 7.9 equally likely characters, not 65. |
| **nanoGPT** | Karpathy's minimal PyTorch GPT implementation. LittleLM's M10 importer reads its character checkpoints directly, without Python. |
| **Context length** | Maximum number of tokens the model can attend over. |
| **Cross-entropy** | Loss = mean negative log-probability assigned to the correct next token. |
| **d_head** | Width of one attention head: `d_model / n_heads`. Scores are divided by `√d_head`. |
| **d_model** | Width of the residual stream; the embedding dimension. |
| **Embedding** | A learned vector representing a token (or a position). |
| **Head** | One attention computation with its own projections; a layer runs several in parallel over slices of the width (multi-head attention). |
| **Key** | A position's "advertisement": the vector a query is compared with to score how relevant that position is. |
| **Query** | A position's "question": the vector compared with every key to decide where to look. |
| **Value** | What a position passes on if it is attended to; the output is the attention-weighted average of values. |
| **Greedy decoding** | Always taking the most likely token (`arg-max`); deterministic, and prone to repeating itself. |
| **Gradient** | The derivative of the loss with respect to a parameter; the direction to move against. |
| **Layer norm** | Per-position normalisation that keeps activations in a healthy range. |
| **Nucleus (top-p) sampling** | Keeping the smallest set of most likely tokens whose probabilities sum to at least `p`, renormalising, and drawing from that. |
| **Learning-rate schedule** | The learning rate per step: a linear warm-up, then a decay to a fraction of the peak (`LRSchedule`). |
| **Logit** | Unnormalised score for a vocabulary entry, before softmax. |
| **Logits head** | The final linear layer (`d_model → vocab`) that produces the logits; also called the output head. |
| **Held-out text (validation split)** | The part of the corpus that is never trained on; its loss is the honest measure of learning. |
| **Overfitting** | Learning the training text instead of the language: the training loss keeps falling while the loss on held-out text rises or stops falling. |
| **Pre-norm** | Block layout that applies layer norm to a sub-layer's *input* (`x + SubLayer(LN(x))`); the residual stream itself stays unnormalised. |
| **Residual stream** | The vector at each position that flows unchanged through all the blocks, to which every sub-layer adds a correction. |
| **Loss** | A single number measuring how wrong the model is; lower is better. |
| **Parameter** | A learned weight or bias. "800k parameters" counts these, not attention weights. |
| **Top-1 accuracy** | The fraction of positions whose arg-max logit is the actual next token. It is measured alongside loss, but it is not what training optimises. |
| **Prefill / decode** | Prefill is the one causal pass that fills the KV cache with a prompt; decode is each subsequent one-position pass. |
| **Bigram repetition** | In `compare`, `1 − distinct adjacent token pairs / total adjacent pairs`. A crude repetition indicator, not a quality score. |
| **Residual connection** | `x + SubLayer(x)`: a shortcut around a sub-layer that makes deep stacks trainable. |
| **Softmax** | Turns logits into a probability distribution that sums to 1. |
| **Sampling** | Choosing the next token at random in proportion to its probability, instead of always taking the most likely one. |
| **Scaled dot-product attention** | `softmax(q·kᵀ/√d)·v`: the attention formula. |
| **Self-attention** | Attention whose queries, keys and values all come from the same sequence. |
| **Temperature** | Divisor applied to logits before softmax; higher = more random sampling. |
| **Token** | The atomic unit of text the model sees (here: a character). |
| **Top-k / nucleus** | Sampling filters that keep only the k most probable / the smallest set summing to p tokens. |
| **Top-k sampling** | Keeping only the `k` most likely tokens before drawing. |
| **Weight (parameter)** | A learned multiplier on a connection between neurons. |
| **Weight (attention)** | A data-dependent number from the attention softmax; not learned. |
| **Warm-up** | The first steps of training at a fraction of the peak learning rate, while the optimiser's averages fill. |
| **Weight decay** | Pulling every weight towards zero by a fraction of the learning rate each step (`θ ← θ − lr·λ·θ`); in AdamW only for matrices and embeddings. |

---

## 9. Where each piece comes from

A date stamp for every component, milestone by milestone. It makes one point vividly: the parts we
build up to and including M4 are 1943–2011 technology; the parts that make this an *LLM* rather than a
1990s neural network arrive with M5–M7, in 2014–2019. The 1990s idea was not wrong — six missing
ingredients (a non-saturating activation, sane initialisation, normalisation, residual connections,
a better optimiser, and later attention) plus data and compute are what turned the same 1986 algorithm
into ChatGPT. M5 lands attention, M6 the block, M7 the optimiser and the schedule.

### 9.1 What is in the repository so far

| Piece | Milestone | Origin | In a 1990s home experiment? |
|-------|-----------|--------|-----------------------------|
| Neuron: weighted sum + bias + non-linearity | M3 | McCulloch & Pitts 1943; Rosenblatt 1958 | ✅ identical |
| Matrix multiplication as the layer | M1 | Rumelhart, Hinton & Williams 1986; BLAS 1979 | ✅ (in MATLAB) |
| Backpropagation: chain rule applied backwards | M2 | Linnainmaa's reverse mode 1970; Werbos 1974; popularised 1986 | ✅ the core |
| Softmax + cross-entropy | M1–M2 | Bridle 1989–1990 | ✅ (often MSE instead) |
| Stochastic gradient descent | M3 | Robbins & Monro 1951; standard by 1986 | ✅ |
| A general autograd engine (one derivative per operation) | M2 | Reverse mode 1970; Theano 2010; PyTorch 2016 | ⚠️ the math yes, the engine no — derivatives were hand-derived per network |
| ReLU, GELU activations | M2–M3 | ReLU popularised 2010; GELU 2016 | ❌ sigmoid or tanh |
| Layer normalisation | M2 | BatchNorm 2015; LayerNorm 2016 | ❌ did not exist |
| Log-sum-exp stable softmax | M1–M2 | Known, not universal practice | ⚠️ |
| Weight initialisation (Xavier / Kaiming) | M3 | Glorot & Bengio 2010; He et al. 2015 | ❌ "small random numbers" |
| Character-level language modelling | M4 | NETtalk 1987; Sutskever et al. 2011 | ✅ |
| **Attention**: every token looks at every other token (queries, keys, values, the causal mask) | M5 | Bahdanau et al. 2014 (inside RNN translators); scaled dot-product by Luong et al. 2015 | ❌ did not exist |
| **Multi-head self-attention**, the block's routing layer | M5 | Vaswani et al. 2017 | ❌ |
| **Residual (skip) connections** `x + f(x)` around every sub-layer | M6 | Highway networks 2015; ResNet 2015 | ❌ |
| **The Transformer block**: pre-norm attention + MLP with shortcuts; the decoder-only GPT stack | M6 | Vaswani et al. **2017**; pre-norm 2019 | ❌ |
| **AdamW** (Adam with decoupled weight decay) — the optimiser that trains every GPT | M7 | Kingma & Ba 2014; Loshchilov & Hutter 2017 | ❌ plain SGD or momentum |
| **Learning-rate warm-up and cosine decay** | M7 | Warm-up: Vaswani et al. 2017; cosine decay: Loshchilov & Hutter 2017 | ❌ a constant rate |
| **Pretraining a decoder-only Transformer** on next-token prediction over a corpus, with a held-out split to see it learn | M7 | Radford et al. 2018 (GPT-1); held-out splits since the 1980s | ⚠️ the split yes, the model no |
| **Sampling from a trained model**: greedy, temperature, top-k, nucleus filtering — and the autoregressive loop that feeds each token back | M8 | Holtzman et al. 2019 (nucleus); Fan et al. 2018 (top-k); sampling from softmax since the 1990s | ⚠️ the loop yes, from an RNN |

### 9.2 What is still to come — and when it was invented

| Concept | Milestone | Origin |
|---------|-----------|--------|
| Weight tying — **not adopted** (the logits head stays a separate matrix; see the remarks on `Gpt`) | M7 | Press & Wolf 2017; GPT-2 2019 |
| Dropout — **discussed, not implemented** (D-036) | M7, or when overfitting appears | Srivastava et al. 2014 |
| Subword tokenisation (BPE) — a stretch goal; we stay character-level | M10 | Sennrich et al. 2016 |
| KV cache for generation | M10 | ~2018 |
| Not planned: RMSNorm, RoPE, SwiGLU, bf16 training, scaling laws, RLHF | — | 2019–2022 |

### 9.3 "With less math" — a note for anyone who built one of these in the 1990s

The mathematics is unchanged. With a sigmoid, the derivative `σ·(1−σ)` is written once and never seen
again, so the chain rule disappears into a one-liner. Our engine writes one derivative next to every
operation and checks each numerically. That is the same chain rule, made explicit and reusable — which
is what lets M5 add attention without re-deriving the whole network by hand.

---

## 10. References

**Primary papers**

- Vaswani, A. et al. (2017). [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762). NeurIPS 2017. — The Transformer. §3 is our blueprint.
- Radford, A. et al. (2019). [*Language Models are Unsupervised Multitask Learners*](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf). — GPT-2; the decoder-only architecture we copy.
- Radford, A. et al. (2018). [*Improving Language Understanding by Generative Pre-Training*](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf). — GPT-1.

**Sampling**

- Holtzman, A. et al. (2019). [*The Curious Case of Neural Text Degeneration*](https://arxiv.org/abs/1904.09751). ICLR 2020. — Why greedy and unfiltered sampling both fail, and nucleus sampling. D-039.
- Fan, A. et al. (2018). [*Hierarchical Neural Story Generation*](https://arxiv.org/abs/1805.04833). — Top-k sampling.

**Optimisation and regularisation**

- Kingma, D. & Ba, J. (2014). [*Adam: A Method for Stochastic Optimization*](https://arxiv.org/abs/1412.6980). — Adam's two moment estimates and its bias correction (D-031).
- Loshchilov, I. & Hutter, F. (2019). [*Decoupled Weight Decay Regularization*](https://arxiv.org/abs/1711.05101). ICLR 2019. — AdamW: weight decay outside the adaptive scaling (D-031); cosine decay schedules.
- Srivastava, N. et al. (2014). [*Dropout: A Simple Way to Prevent Neural Networks from Overfitting*](https://jmlr.org/papers/v15/srivastava14a.html). — Discussed in D-036, deliberately not used yet.

**Educational implementations** (the spirit of this project)

- Karpathy, A. [*Neural Networks: Zero to Hero*](https://karpathy.ai/zero-to-hero.html) — especially
  [*Let's build GPT*](https://www.youtube.com/watch?v=kCc8FmEb1nY) (video), [micrograd](https://github.com/karpathy/micrograd)
  (autograd in ~100 lines — the model for our M2) and [nanoGPT](https://github.com/karpathy/nanoGPT) (a full GPT in ~300 lines; our M5–M7 reference).
- Alammar, J. (2018). [*The Illustrated Transformer*](https://jalammar.github.io/illustrated-transformer/). — The best visual explanation; our `docs/diagrams/` follow its spirit with our own numbers.
- Sanderson, G. (2024). [*Attention in transformers, visually explained*](https://www.3blue1brown.com/lessons/attention/). — 3Blue1Brown, Deep Learning chapter 6: the same q/k/v notation as ours, animated.
- Bycroft, B. [*LLM Visualization*](https://bbycroft.net/llm). — Interactive 3-D walk-through of a GPT; scroll to the attention block.
- Rush, A. (2018). [*The Annotated Transformer*](https://nlp.seas.harvard.edu/2018/04/03/attention.html). — Line-by-line with commentary.
- 3Blue1Brown (2024). [*But what is a GPT?*](https://www.youtube.com/watch?v=wjZofJX0v4M) and the follow-ups on attention and training. — Intuition for tokens, embeddings and attention.

**Books**

- Goodfellow, Bengio, Courville (2016). [*Deep Learning*](https://www.deeplearningbook.org/). — Chapters 6 (feed-forward networks) and 8 (optimisation) for the maths.
- Prince, S. (2023). [*Understanding Deep Learning*](https://udlbook.github.io/udlbook/). — Free online; chapter 12 covers Transformers.

**Platform**

- Microsoft. [*What's new in .NET 11*](https://learn.microsoft.com/en-us/dotnet/core/whats-new/dotnet-11/overview) and
  [*What's new in C# 15*](https://learn.microsoft.com/en-us/dotnet/csharp/whats-new/csharp-15).
- Microsoft. [*Tensor shape alignment breaking change*](https://learn.microsoft.com/en-us/dotnet/core/compatibility/core-libraries/11/tensor-shape-alignment) — why we steer clear of the `System.Numerics.Tensors` package (D-005).

**Data**

- [*Tiny Shakespeare*](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt) — ~1 MB, the standard "first corpus".
