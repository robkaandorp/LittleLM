namespace LittleLM.Core;

/// <summary>
/// A minimal training loop: forward → loss → backward → update, repeated. M7 grows this into a
/// full trainer with batches, schedules and checkpoints; for M3 it is all we need.
/// </summary>
public static class Train
{
    /// <summary>
    /// One optimisation step on a fixed batch. Returns the loss value before the update.
    /// </summary>
    public static float Step(ILayer model, Tensor x, Tensor target, Func<Tensor, Tensor, Tensor> lossFn, Optimizer optimizer)
    {
        optimizer.ZeroGrad();
        var loss = lossFn(model.Forward(x), target);
        loss.Backward();
        optimizer.Step();
        return loss[0];
    }

    /// <summary>
    /// Runs <paramref name="steps"/> steps and returns the loss after each one. <paramref name="onStep"/>
    /// receives <c>(step, loss)</c> every <paramref name="reportEvery"/> steps for logging.
    /// </summary>
    public static float[] Fit(
        ILayer model,
        Tensor x,
        Tensor target,
        Func<Tensor, Tensor, Tensor> lossFn,
        Optimizer optimizer,
        int steps,
        int reportEvery = 0,
        Action<int, float>? onStep = null)
    {
        var losses = new float[steps];
        for (var i = 0; i < steps; i++)
        {
            losses[i] = Step(model, x, target, lossFn, optimizer);
            if (onStep is not null && reportEvery > 0 && i % reportEvery == 0)
            {
                onStep(i, losses[i]);
            }
        }

        return losses;
    }
}
