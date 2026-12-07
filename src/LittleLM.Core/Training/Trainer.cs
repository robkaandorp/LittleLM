namespace LittleLM.Core;

/// <summary>One logged point of a training run.</summary>
/// <param name="Step">Number of optimisation steps taken before this measurement (1 after the first step).</param>
/// <param name="TrainLoss">Mean loss of the batches since the last log line.</param>
/// <param name="ValidationLoss">Mean loss on the held-out text, or null when not measured at this step.</param>
/// <param name="LearningRate">The learning rate used at this step.</param>
/// <param name="TokensPerSecond">Training positions processed per second since the last log line.</param>
public readonly record struct TrainLog(int Step, float TrainLoss, float? ValidationLoss, float LearningRate, float TokensPerSecond);

/// <summary>
/// The training loop of design §4.1, complete: sample a batch → forward → loss → backward → optimiser step,
/// with a learning-rate schedule, periodic measurement on held-out text, logging, and a loud failure on a
/// non-finite loss.
/// </summary>
/// <remarks>
/// <para>
/// The three sanity checks the field uses for a new model are all one call each: <see cref="Fit"/> on a single
/// fixed batch must drive the loss to near zero (the model *can* learn); the validation loss after a short
/// <see cref="Fit"/> on the corpus must be below <see cref="Baselines.UnigramLoss"/> (it learns something about
/// sequences); and the gradient must be finite throughout (the wiring is right — checked in the tests).
/// </para>
/// <para>
/// The validation loss is measured every <c>validateEvery</c> steps on the same fixed windows every time, so
/// successive numbers are comparable. It is *not* what the optimiser minimises; it is how we notice overfitting:
/// training loss still falling, validation loss rising.
/// </para>
/// </remarks>
public sealed class Trainer
{
    public Gpt Model { get; }

    public Optimizer Optimizer { get; }

    /// <summary>Schedule consulted before every step; the optimiser's learning rate is set from it.</summary>
    public LRSchedule? Schedule { get; }

    public Trainer(Gpt model, Optimizer optimizer, LRSchedule? schedule = null)
    {
        if (model.ParameterCount() != optimizer.Parameters.Sum(p => p.Length) || !optimizer.Parameters.All(p => model.Parameters().Contains(p)))
        {
            throw new ArgumentException("The optimiser must hold exactly the model's parameters.");
        }

        Model = model;
        Optimizer = optimizer;
        Schedule = schedule;
    }

    /// <summary>
    /// One optimisation step on <paramref name="batch"/>. Returns the loss *before* the update. The schedule,
    /// if any, sets the learning rate for this step first.
    /// </summary>
    public float Step(Batch batch, int step)
    {
        if (Schedule is not null)
        {
            Optimizer.SetLearningRate(Schedule.LearningRate(step));
        }

        Optimizer.ZeroGrad();
        var loss = Model.LossOn(batch);
        if (!float.IsFinite(loss[0]))
        {
            throw new InvalidOperationException($"Step {step}: the loss is {loss[0]}; the model has diverged (try a lower learning rate).");
        }

        loss.Backward();
        Optimizer.Step();
        return loss[0];
    }

    /// <summary>
    /// Runs <paramref name="steps"/> steps on random batches from <paramref name="data"/>, returning one log line
    /// every <paramref name="logEvery"/> steps (and at the first and last step). The validation loss is measured
    /// every <paramref name="validateEvery"/> steps.
    /// </summary>
    public List<TrainLog> Fit(DataLoader data, int steps, int logEvery = 100, int validateEvery = 500, Action<TrainLog>? onLog = null)
    {
        var logs = new List<TrainLog>();
        var sinceLog = 0;
        var lossSum = 0d;
        var positions = 0;
        var clock = System.Diagnostics.Stopwatch.StartNew();
        long lastLogMs = 0;
        for (var step = 1; step <= steps; step++)
        {
            var batch = data.NextBatch();
            lossSum += Step(batch, step - 1);
            sinceLog++;
            positions += batch.Positions;
            if (step == 1 || step == steps || step % logEvery == 0)
            {
                var trainedMs = clock.ElapsedMilliseconds - lastLogMs;   // before the validation below, which is not training
                float? validation = validateEvery > 0 && (step == steps || step % validateEvery == 0) ? Validate(data) : null;
                var log = new TrainLog(step, (float)(lossSum / sinceLog), validation, Optimizer.LearningRate, positions * 1000f / trainedMs);
                logs.Add(log);
                onLog?.Invoke(log);
                sinceLog = 0;
                lossSum = 0;
                positions = 0;
                lastLogMs = clock.ElapsedMilliseconds;
            }
        }

        return logs;
    }

    /// <summary>
    /// Overfits a single fixed batch for <paramref name="steps"/> steps and returns the loss after the last one:
    /// the "can it learn at all" sanity check. A healthy model reaches a loss near zero here whatever the
    /// data looks like; one that cannot has a wiring bug, not a hyper-parameter problem.
    /// </summary>
    public float OverfitBatch(Batch batch, int steps)
    {
        for (var step = 0; step < steps; step++)
        {
            Step(batch, step);
        }

        using var _ = GradMode.NoGrad();
        return Model.LossOn(batch)[0];
    }

    /// <summary>Mean loss over every validation batch of <paramref name="data"/>: text the model never trained on.</summary>
    public float Validate(DataLoader data)
    {
        using var _ = GradMode.NoGrad();
        double total = 0;
        var count = 0;
        foreach (var batch in data.ValidationBatches())
        {
            total += Model.LossOn(batch)[0] * batch.Positions;
            count += batch.Positions;
        }

        return (float)(total / count);
    }
}

