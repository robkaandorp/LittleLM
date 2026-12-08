using LittleLM.Core;

namespace LittleLM.Tests;

/// <summary>
/// Training a GPT end to end (design §4.1): AdamW, the learning-rate schedule, batches from a corpus, the
/// training loop with its sanity checks, and the checkpoint. The numbers in the hand-computed tests are worked
/// out in the comments next to the assertions, not copied from the code.
/// </summary>
public sealed class TrainerTests
{
    private const float Epsilon = 1e-5f;

    // ------------------------------------------------------------ AdamW

    [Fact]
    public void AdamWFirstStepIsExactlyTheLearningRate()
    {
        // One parameter θ = 1, gradient g = 0.5, lr = 0.1, β₁ = 0.9, β₂ = 0.95, no weight decay.
        //   m = 0.9·0 + 0.1·0.5 = 0.05        v = 0.95·0 + 0.05·0.5² = 0.0125
        //   m̂ = m / (1 − β₁) = 0.05 / 0.1 = 0.5     v̂ = v / (1 − β₂) = 0.0125 / 0.05 = 0.25
        //   step = lr · m̂ / (√v̂ + ε) = 0.1 · 0.5 / (0.5 + 1e-8) ≈ 0.1
        //   θ ← 1 − 0.1 = 0.9. The bias correction makes the very first step a full lr-sized step.
        var w = Tensor.Of(1f).RequireGrad();
        var opt = new AdamW([w], learningRate: 0.1f, weightDecay: 0f);
        (w * 0.5f).Sum().Backward();   // d(w·0.5)/dw = 0.5

        opt.Step();

        Assert.Equal(0.9f, w.Data[0], 1e-6f);
        Assert.Equal(1, opt.Steps);
    }

    [Fact]
    public void AdamWSecondStepWithTheSameGradientIsAlsoOneLearningRate()
    {
        // Step 2 with the same gradient 0.5: m = 0.9·0.05 + 0.05 = 0.095, m̂ = 0.095 / (1 − 0.81) = 0.5;
        // v = 0.95·0.0125 + 0.05·0.25 = 0.024375, v̂ = 0.024375 / (1 − 0.9025) = 0.25. Again 0.5 / 0.5 = 1,
        // so θ = 1 − 2·0.1 = 0.8: for a constant gradient the bias-corrected ratio is exact at every step.
        var w = Tensor.Of(1f).RequireGrad();
        var opt = new AdamW([w], learningRate: 0.1f, weightDecay: 0f);

        for (var step = 0; step < 2; step++)
        {
            opt.ZeroGrad();   // gradients accumulate across backward passes (D-016); without this the second one is 1.0
            (w * 0.5f).Sum().Backward();
            opt.Step();
        }

        Assert.Equal(0.8f, w.Data[0], 1e-5f);
    }

    [Fact]
    public void AdamStepSizeDoesNotDependOnTheGradientScale()
    {
        // The point of the v̂ division: a gradient of 50 gives m̂ = 50 and v̂ = 2500, and 50 / √2500 = 1 —
        // the same step as a gradient of 0.5. Plain SGD would move 100× further on the larger one.
        var small = Tensor.Of(1f).RequireGrad();
        var large = Tensor.Of(1f).RequireGrad();
        var opt = new AdamW([small, large], learningRate: 0.1f, weightDecay: 0f);
        (small * 0.5f).Sum().Backward();
        (large * 50f).Sum().Backward();

        opt.Step();

        Assert.Equal(small.Data[0], large.Data[0], Epsilon);
        Assert.Equal(0.9f, large.Data[0], 1e-5f);
    }

    [Fact]
    public void AdamWDecaysWeightsIndependentlyOfTheGradient()
    {
        // Same first step, with weight decay λ = 0.1 on a matrix (rank 2). Decoupled: θ ← θ − lr·λ·θ
        // besides the gradient step, so θ = 1 − 0.1·1 − 0.1·0.1·1 = 0.89. With L2 added to the gradient
        // instead (plain Adam) the decay would be 0.1·λ·θ = 0.01 *as a gradient*, then divided by √v̂ —
        // a different number for every gradient history.
        var w = Tensor.FromRows([1f, 1f], [1f, 1f]).RequireGrad();
        var opt = new AdamW([w], learningRate: 0.1f, weightDecay: 0.1f);
        (w * 0.5f).Sum().Backward();

        opt.Step();

        Assert.All(w.Data, v => Assert.Equal(0.89f, v, 1e-5f));
    }

    [Fact]
    public void AdamWLeavesBiasesAndLayerNormsUndecayed()
    {
        // Default rule: only tensors of rank ≥ 2 decay. A vector (bias, layer norm) with zero gradient
        // contribution gets m = v = 0 and moves by nothing; the same vector declared decaying moves by
        // lr·λ·θ = 0.1·0.1·2 = 0.02.
        var plain = Tensor.Of(2f, 2f).RequireGrad();
        var decayed = Tensor.Of(2f, 2f).RequireGrad();
        var matrix = Tensor.FromRows([1f, 1f], [1f, 1f]).RequireGrad();
        var opt = new AdamW([plain, matrix], learningRate: 0.1f, weightDecay: 0.1f);
        var optDecay = new AdamW([decayed, matrix], learningRate: 0.1f, weightDecay: 0.1f, decay: _ => true);
        var loss = (plain * 0f).Sum() + (decayed * 0f).Sum() + (matrix * 1f).Sum();   // zero gradient for the vectors
        loss.Backward();
        opt.Step();
        optDecay.Step();

        Assert.All(plain.Data, v => Assert.Equal(2f, v));
        Assert.All(decayed.Data, v => Assert.Equal(1.98f, v, 1e-6f));
    }

    [Fact]
    public void AdamWUsesTheLearningRateSetAfterConstruction()
    {
        // A schedule rewrites the learning rate before every step; the decay and the step must both use
        // the new value: θ = 1 − 0.01·1 (step) − 0.01·0.1·1 (decay) = 0.989.
        var w = Tensor.FromRows([1f]).RequireGrad();   // rank 2, so it decays
        var opt = new AdamW([w], learningRate: 0.1f, weightDecay: 0.1f);
        (w * 0.5f).Sum().Backward();
        opt.SetLearningRate(0.01f);

        opt.Step();

        Assert.Equal(0.989f, w.Data[0], 1e-6f);
        Assert.Equal(0.01f, opt.LearningRate);
    }

    [Fact]
    public void AdamWStepWithoutGradientThrows()
    {
        var w = Tensor.Of(1f).RequireGrad();
        Assert.Throws<InvalidOperationException>(() => new AdamW([w], 0.1f).Step());
    }

    // ------------------------------------------------------------ learning-rate schedule

    [Fact]
    public void WarmupCosineHandValues()
    {
        var schedule = LRSchedule.WarmupCosine(peak: 1f, warmupSteps: 4, totalSteps: 14, minFactor: 0.5f);

        // Warm-up: lr(t) = peak·(t + 1)/warmup for t < warmup — a quarter, a half, three quarters, the peak.
        Assert.Equal(0.25f, schedule.LearningRate(0), Epsilon);
        Assert.Equal(0.5f, schedule.LearningRate(1), Epsilon);
        Assert.Equal(0.75f, schedule.LearningRate(2), Epsilon);
        Assert.Equal(1f, schedule.LearningRate(3), Epsilon);

        // Decay over progress p = (t − warmup)/(total − warmup), from 0 at t = warmup to 1 at t = total:
        // factor = min + (1 − min)·½·(1 + cos(π·p)). 10 decay steps: p = 0, 0.3, 0.5, 0.9, 1.
        Assert.Equal(1f, schedule.LearningRate(4), Epsilon);                                            // cos 0 = 1 → ½ + ½ = 1
        Assert.Equal(0.5f + 0.5f * 0.5f * (1f + MathF.Cos(MathF.PI * 0.3f)), schedule.LearningRate(7), Epsilon);
        Assert.Equal(0.75f, schedule.LearningRate(9), Epsilon);                                         // cos ½π = 0 → ½
        Assert.Equal(0.5f + 0.25f * (1f + MathF.Cos(MathF.PI * 0.9f)), schedule.LearningRate(13), Epsilon);   // the last training step: p = 0.9
        Assert.Equal(0.5f, schedule.LearningRate(14), Epsilon);                                          // cos π = −1 → the floor

        // Past the end the learning rate stays at its floor rather than rising again.
        Assert.Equal(schedule.LearningRate(14), schedule.LearningRate(1_000));
    }

    [Fact]
    public void WarmupNeverYieldsAZeroLearningRate()
    {
        // Step 0 is (0 + 1)/warmup of the peak, not 0/warmup: the first step must move, and Adam's
        // bias correction makes it a full-sized step in the right direction.
        var schedule = LRSchedule.WarmupCosine(3e-3f, 100, 1000);

        Assert.Equal(3e-5f, schedule.LearningRate(0), Epsilon);
        Assert.True(schedule.LearningRate(1000) < 3e-3f);
        Assert.True(schedule.LearningRate(1000) > 0f);
    }

    [Fact]
    public void LinearScheduleIsAStraightLine()
    {
        var schedule = LRSchedule.WarmupLinear(1f, warmupSteps: 0, totalSteps: 10, minFactor: 0f);

        Assert.Equal(1f, schedule.LearningRate(0), Epsilon);
        Assert.Equal(0.5f, schedule.LearningRate(5), Epsilon);
        Assert.Equal(0f, schedule.LearningRate(10), Epsilon);
    }

    [Fact]
    public void ConstantScheduleNeverChanges()
    {
        var schedule = LRSchedule.Constant(0.1f);

        Assert.Equal(0.1f, schedule.LearningRate(0));
        Assert.Equal(0.1f, schedule.LearningRate(123_456));
    }

    // ------------------------------------------------------------ batches

    [Fact]
    public void BatchTargetsAreTheInputsShiftedByOne()
    {
        // ids[i] = i, so a window starting at s is inputs [s … s+T−1] and targets [s+1 … s+T]: the
        // continuation of the same text. A window of T + 1 tokens yields T predictions.
        var data = Enumerable.Range(0, 1000).ToArray();
        var loader = new DataLoader(data, context: 8, batchSize: 3, new Random(1));
        var batch = loader.NextBatch();

        Assert.Equal(24, batch.Inputs.Length);
        Assert.Equal(24, batch.Positions);
        for (var b = 0; b < 3; b++)
        {
            var start = batch.Inputs[b * 8];
            for (var t = 0; t < 8; t++)
            {
                Assert.Equal(start + t, batch.Inputs[b * 8 + t]);
                Assert.Equal(start + t + 1, batch.Targets[b * 8 + t]);
            }
        }
    }

    [Fact]
    public void TrainingWindowsStayInsideTheTrainingText()
    {
        // Every training input *and* target is below TrainEnd: no training step ever sees held-out text.
        var data = Enumerable.Range(0, 1000).ToArray();
        var loader = new DataLoader(data, context: 8, batchSize: 4, new Random(1), trainFraction: 0.5f);

        Assert.Equal(500, loader.TrainEnd);
        Assert.Equal(500, loader.ValidationTokens);
        for (var i = 0; i < 50; i++)
        {
            var batch = loader.NextBatch();
            Assert.All(batch.Inputs, id => Assert.True(id < loader.TrainEnd));
            Assert.All(batch.Targets, id => Assert.True(id < loader.TrainEnd));
        }
    }

    [Fact]
    public void ValidationBatchesTileTheHeldOutTextInAFixedOrder()
    {
        // With ids[i] = i the validation windows can be read straight off the data: window k starts at
        // TrainEnd + k·context, every token of the held-out text is a target exactly once, and the same
        // windows come back on every call — otherwise successive validation losses would not compare.
        var data = Enumerable.Range(0, 1000).ToArray();
        var loader = new DataLoader(data, context: 8, batchSize: 3, new Random(1), trainFraction: 0.5f);
        var first = loader.ValidationBatches().SelectMany(b => b.Targets).ToArray();
        var again = loader.ValidationBatches().SelectMany(b => b.Targets).ToArray();

        Assert.Equal(first, again);
        // 62 whole windows of 8 fit in the 500 held-out tokens (a window needs 8 + 1); they cover targets
        // 501 … 996. The last three tokens are never a target: there is nothing left to pair them with.
        Assert.Equal(496, first.Length);
        Assert.Equal(Enumerable.Range(501, 496), first);
        var batches = loader.ValidationBatches().ToList();
        Assert.Equal(21, batches.Count);   // 62 windows = 20 full batches of 3 + one of 2
        Assert.Equal(2, batches[^1].BatchSize);
        Assert.All(batches[..^1], b => Assert.Equal(3, b.BatchSize));
    }

    [Fact]
    public void DataLoaderRejectsImpossibleSettings()
    {
        Assert.Throws<ArgumentException>(() => new DataLoader([1, 2], 8, 3, new Random(1)));                 // no window fits
        Assert.Throws<ArgumentException>(() => new DataLoader(new int[100], 0, 3, new Random(1)));
        Assert.Throws<ArgumentException>(() => new DataLoader(new int[100], 8, 0, new Random(1)));
        Assert.Throws<ArgumentException>(() => new DataLoader(new int[100], 8, 3, new Random(1), 1f));
    }

    // ------------------------------------------------------------ baselines

    [Fact]
    public void UnigramBaselineHandValue()
    {
        // Training counts: 0 twice, 1 three times (vocab 2, Laplace ½): p(0) = 2.5/6, p(1) = 3.5/6.
        // Validation 0,1,0,1 contains each twice: loss = −(2·ln(2.5/6) + 2·ln(3.5/6))/4 = ½·ln(36/8.75) ≈ 0.707.
        int[] train = [0, 1, 0, 1, 1];
        int[] validation = [0, 1, 0, 1];

        var loss = Baselines.UnigramLoss(train, validation, vocabSize: 2);

        Assert.Equal(0.5 * Math.Log(36 / 8.75), loss, 1e-6);
        Assert.Equal(0.7072, loss, 1e-3);
    }

    [Fact]
    public void BigramBaselineHandValue()
    {
        // Training pairs (a→b): 0→1 twice, 1→0 once, 1→1 once; after 0 there were 2 tokens, after 1 two.
        //   p(1 | 0) = (2 + ½)/(2 + 1) = 5/6      p(0 | 1) = (1 + ½)/(2 + 1) = ½
        // Validation pairs: 0→1, 1→0, 0→1: loss = −(2·ln(5/6) + ln ½)/3 ≈ 0.353.
        int[] train = [0, 1, 0, 1, 1];
        int[] validation = [0, 1, 0, 1];

        var loss = Baselines.BigramLoss(train, validation, vocabSize: 2);

        Assert.Equal(-(2 * Math.Log(5 / 6.0) + Math.Log(0.5)) / 3, loss, 1e-6);
        Assert.Equal(0.3526, loss, 1e-3);
    }

    [Fact]
    public void BaselinesNeverAssignZeroProbabilityToAnUnseenToken()
    {
        // A symbol that never occurs in training still has probability ½·vocab/(total + ½·vocab): the loss is
        // large, but finite — the comparison with a trained model stays meaningful.
        int[] train = [0, 0, 0, 0, 0];
        int[] validation = [1, 1];

        var loss = Baselines.UnigramLoss(train, validation, vocabSize: 2);

        Assert.True(float.IsFinite(loss));
        Assert.Equal(-Math.Log(0.5 / 6.0), loss, 1e-6);
    }

    // ------------------------------------------------------------ the loop

    /// <summary>A model small enough to train inside a test: one block, width 32, context 32.</summary>
    private static Gpt TinyModel(int vocabSize, int seed) => new(new GptConfig(vocabSize, 32, 32, 1, 4, 64), new Random(seed));

    [Fact]
    public void OverfitOneBatchDrivesTheLossToNearZero()
    {
        // The standard sanity test for a new architecture: can it learn *at all*? One fixed batch, 150
        // steps of AdamW. ln(45) ≈ 3.8 at the start; a healthy model memorises the batch to < 0.05.
        var corpus = Corpus.English(7, 6_000);
        var tokenizer = Tokenizer.FromText(corpus);
        var loader = new DataLoader(tokenizer.Encode(corpus), 32, 4, new Random(3));
        var model = TinyModel(tokenizer.VocabSize, 11);
        var trainer = new Trainer(model, new AdamW(model.Parameters(), 3e-3f));
        var batch = loader.NextBatch();
        var initial = model.LossOn(batch)[0];

        var final = trainer.OverfitBatch(batch, 150);

        Assert.Equal(MathF.Log(tokenizer.VocabSize), initial, 0.1f);
        Assert.True(final < 0.05f, $"loss {initial:F3} → {final:F4}");
        Assert.False(model.HasNonFiniteParameters());
    }

    [Fact]
    public void ShortTrainingBeatsTheUnigramBaseline()
    {
        // The second sanity test: does it learn something about *sequences*? 200 steps on random batches
        // from a corpus, then the loss on text it never trained on — below what token frequencies alone
        // achieve by a clear margin.
        var corpus = Corpus.English(7, 6_000);
        var tokenizer = Tokenizer.FromText(corpus);
        var ids = tokenizer.Encode(corpus);
        var loader = new DataLoader(ids, 32, 4, new Random(3));
        var train = ids.AsSpan(0, loader.TrainEnd).ToArray();
        var validation = ids.AsSpan(loader.TrainEnd).ToArray();
        var unigram = Baselines.UnigramLoss(train, validation, tokenizer.VocabSize);
        var model = TinyModel(tokenizer.VocabSize, 12);
        var trainer = new Trainer(model, new AdamW(model.Parameters(), 3e-3f), LRSchedule.WarmupCosine(3e-3f, 20, 200));

        var logs = trainer.Fit(loader, steps: 200, logEvery: 100, validateEvery: 100);

        var heldOut = trainer.Validate(loader);
        Assert.True(heldOut < unigram - 0.5f, $"validation loss {heldOut:F3} against the unigram baseline {unigram:F3}");
        Assert.True(logs[0].TrainLoss > 3.5f, $"an untrained model should be near ln(vocab), not {logs[0].TrainLoss:F3}");
        Assert.True(logs[^1].TrainLoss < logs[0].TrainLoss - 1f);
        Assert.NotNull(logs[^1].ValidationLoss);
        Assert.Equal(heldOut, logs[^1].ValidationLoss!.Value, Epsilon);
        Assert.True(logs[^1].TokensPerSecond > 0f);
    }

    [Fact]
    public void TrainerUsesTheScheduleLearningRateForEveryStep()
    {
        var model = TinyModel(45, 13);
        var optimizer = new AdamW(model.Parameters(), learningRate: 99f);
        var trainer = new Trainer(model, optimizer, LRSchedule.WarmupCosine(1e-3f, warmupSteps: 2, totalSteps: 4));
        var batch = new Batch(new int[32], new int[32], 1, 32);

        trainer.Step(batch, 0);
        Assert.Equal(5e-4f, optimizer.LearningRate, 1e-7f);   // 1e-3 · 1/2
        trainer.Step(batch, 1);
        Assert.Equal(1e-3f, optimizer.LearningRate, 1e-7f);   // 1e-3 · 2/2 = the peak
    }

    [Fact]
    public void TrainerRejectsAnOptimizerForOtherParameters()
    {
        var model = TinyModel(45, 13);
        Assert.Throws<ArgumentException>(() => new Trainer(model, new AdamW([Tensor.Of(1f).RequireGrad()], 0.1f)));
    }

    [Fact]
    public void DivergedTrainingFailsLoudlyWithTheStepNumber()
    {
        // A learning rate of 1e30 blows the weights up to ±1e30 within a step or two; products of
        // such weights overflow to ∞, and ∞ − ∞ is NaN. The loop must stop here, not log "NaN" for
        // a thousand more steps.
        var model = TinyModel(45, 14);
        var trainer = new Trainer(model, new AdamW(model.Parameters(), learningRate: 1e30f));
        var batch = new Batch(new int[32], new int[32], 1, 32);

        var error = Assert.Throws<InvalidOperationException>(() =>
        {
            for (var step = 0; step < 10; step++)
            {
                trainer.Step(batch, step);
            }
        });

        Assert.Contains("Step", error.Message);
        Assert.Contains("NaN", error.Message);
    }

    [Fact]
    public void TrainingLossIsTheLossBeforeTheUpdate()
    {
        // Step() reports the loss it computed, i.e. before the optimiser moved the parameters; the same
        // batch measured afterwards is lower, which is what "the loss went down" means.
        var model = TinyModel(45, 15);
        var trainer = new Trainer(model, new AdamW(model.Parameters(), 1e-2f));
        var batch = new Batch(new int[32], new int[32], 1, 32);
        var before = trainer.Step(batch, 0);

        Assert.True(trainer.OverfitBatch(batch, 0) <= before);
        Assert.True(trainer.OverfitBatch(batch, 0) < before, "one AdamW step with lr 1e-2 must lower the loss");
    }

    // ------------------------------------------------------------ checkpoint

    [Fact]
    public void CheckpointRoundTripsEveryParameterAndThePrediction()
    {
        var tokenizer = Tokenizer.FromText("ROMEO: the quick brown fox\n");
        var model = TinyModel(tokenizer.VocabSize, 16);
        var batch = new Batch(Enumerable.Range(0, 32).Select(i => i % tokenizer.VocabSize).ToArray(), new int[32], 1, 32);
        var original = model.Forward(batch.Inputs, 1);
        var path = Path.Combine(Path.GetTempPath(), $"littlelm-{Guid.NewGuid():N}.lm");
        try
        {
            Checkpoint.Save(model, tokenizer, path);
            var reloaded = Checkpoint.Load(path, new Random(99));
            var reloadedLogits = reloaded.Model.Forward(batch.Inputs, 1);

            Assert.Equal(model.Config, reloaded.Model.Config);
            Assert.Equal(model.ParameterCount(), reloaded.Model.ParameterCount());
            foreach (var (a, b) in model.Parameters().Zip(reloaded.Model.Parameters()))
            {
                Assert.Equal(a.Data, b.Data);
            }

            Assert.Equal(original.Data, reloadedLogits.Data);
            Assert.Equal(tokenizer.VocabSize, reloaded.Tokenizer.VocabSize);   // the vocabulary travels with the weights
            Assert.Equal("R", reloaded.Tokenizer.CharOf(tokenizer.IdOf('R')).ToString());
            Assert.Equal("ROMEO:\n", reloaded.Tokenizer.Decode(tokenizer.Encode("ROMEO:\n")));
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public void CheckpointIsFourBytesPerNumberAndNothingElse()
    {
        // 4 magic + 4 version + 7·4 configuration + 4 GELU + 1 bias + 4 vocabulary count + 2·45 characters
        // + 4 tensor count = 139 bytes (version 3; version 2 was 134 without the activation/bias flags),
        // then per tensor 4 length + 4·values.
        var tokenizer = Tokenizer.FromCharacters(new string(Enumerable.Range(32, 45).Select(i => (char)i).ToArray()));
        var model = TinyModel(45, 17);
        var path = Path.Combine(Path.GetTempPath(), $"littlelm-{Guid.NewGuid():N}.lm");
        try
        {
            Checkpoint.Save(model, tokenizer, path);
            var tensors = model.Parameters().Count;

            Assert.Equal(139 + 4 * tensors + 4L * model.ParameterCount(), new FileInfo(path).Length);
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public void CheckpointVersionTwoLoadsWithBiasesAndTanhGelu()
    {
        // Version 3 inserted GeluKind (int32) and Bias (bool) after InitStd. Version 2 did not have
        // them: it means the tanh approximation and the biases every pre-M10 model was trained with.
        var tokenizer = Tokenizer.FromText("ROMEO: the quick brown fox\n");
        var model = TinyModel(tokenizer.VocabSize, 16);
        var path = Path.Combine(Path.GetTempPath(), $"littlelm-v2-{Guid.NewGuid():N}.lm");
        try
        {
            Checkpoint.Save(model, tokenizer, path);
            var v3 = File.ReadAllBytes(path);
            var v2 = new byte[v3.Length - 5];
            using (var writer = new BinaryWriter(File.Create(path)))
            {
                writer.Write(v3, 0, 4);                 // magic
                writer.Write(2);                        // version
                writer.Write(v3, 8, 7 * 4);             // six architecture ints + the float init std
                writer.Write(v3, 8 + 7 * 4 + 5, v2.Length - (8 + 7 * 4));
            }

            var reloaded = Checkpoint.Load(path, new Random(99));
            Assert.Equal(GeluKind.TanhApproximate, reloaded.Model.Config.Gelu);
            Assert.True(reloaded.Model.Config.Bias);
            Assert.Equal(model.ParameterCount(), reloaded.Model.ParameterCount());
            foreach (var (a, b) in model.Parameters().Zip(reloaded.Model.Parameters()))
            {
                Assert.Equal(a.Data, b.Data);
            }
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public void CheckpointRefusesAVersionWithoutAVocabulary()
    {
        // Milestone 7 wrote version 1: the same layout without the vocabulary. Rewriting the version field of a
        // current file back to 1 must fail with a message that says what to do, not with a garbled model.
        var tokenizer = Tokenizer.FromCharacters(new string(Enumerable.Range(32, 45).Select(i => (char)i).ToArray()));
        var model = TinyModel(45, 18);
        var path = Path.Combine(Path.GetTempPath(), $"littlelm-{Guid.NewGuid():N}.lm");
        try
        {
            Checkpoint.Save(model, tokenizer, path);
            using (var stream = File.Open(path, FileMode.Open))
            {
                stream.Position = 4;   // after the magic
                stream.WriteByte(1);
            }

            var error = Assert.Throws<InvalidDataException>(() => Checkpoint.Load(path, new Random(1)));
            Assert.Contains("milestone 7", error.Message);
        }
        finally
        {
            File.Delete(path);
        }
    }
    [Fact]
    public void CheckpointLoadRejectsOtherFiles()
    {
        var path = Path.Combine(Path.GetTempPath(), $"littlelm-{Guid.NewGuid():N}.lm");
        try
        {
            File.WriteAllText(path, "not a checkpoint");
            Assert.Throws<InvalidDataException>(() => Checkpoint.Load(path, new Random(1)));
        }
        finally
        {
            File.Delete(path);
        }
    }

    // ------------------------------------------------------------ a corpus for the tests

    /// <summary>
    /// A deterministic stand-in for a real corpus: the hundred most common English words in random order,
    /// with Zipf-like frequencies. It has no grammar, but it has English's letter statistics — a space after
    /// every few letters, a capital at the start of some sentences — which is exactly what a character model
    /// must learn to beat the unigram baseline.
    /// </summary>
    private static class Corpus
    {
        private const string Words = "the of and a to in is you that it he was for on are as with his they I at be this have from or one had by word but not what all were we when your can said there use an each which she do how their if will up other about out many then them these so some her would make like him into time has look two more write go see number no way could people my than first water been call who oil its now find long down day did get come made may part";

        public static string English(int seed, int characters)
        {
            var words = Words.Split(' ');
            var random = new Random(seed);
            var weight = new double[words.Length];
            for (var i = 0; i < words.Length; i++)
            {
                weight[i] = 1 / (double)(i + 2);   // the second word half as often as the first, …
            }

            double total = 0;
            foreach (var w in weight) total += w;
            var text = new System.Text.StringBuilder();
            while (text.Length < characters)
            {
                var length = random.Next(3, 12);
                for (var w = 0; w < length; w++)
                {
                    var pick = random.NextDouble() * total;
                    var i = 0;
                    while (pick > weight[i])
                    {
                        pick -= weight[i];
                        i++;
                    }

                    var word = words[i];
                    if (w == 0 && random.Next(4) == 0)
                    {
                        word = char.ToUpper(word[0]) + word[1..];
                    }

                    text.Append(w == 0 ? word : " " + word);
                }

                text.Append(random.Next(10) < 7 ? ". " : random.Next(2) == 0 ? ", " : "\n");
                if (random.Next(12) == 0)
                {
                    text.Append('\n');
                }
            }

            return text.ToString();
        }
    }
}
