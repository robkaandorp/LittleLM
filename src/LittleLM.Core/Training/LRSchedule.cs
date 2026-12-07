namespace LittleLM.Core;

/// <summary>A learning-rate schedule: which learning rate an optimiser should use at a given step.</summary>
public abstract class LRSchedule
{
    /// <param name="step">0-based: the first step uses <c>LearningRate(0)</c>.</param>
    public abstract float LearningRate(int step);

    /// <summary>Warm up linearly from 0 to the peak over <paramref name="warmupSteps"/>, then a cosine down to
    /// <paramref name="minFactor"/> × peak at <paramref name="totalSteps"/> — the schedule nanoGPT uses, and ours.</summary>
    public static LRSchedule WarmupCosine(float peak, int warmupSteps, int totalSteps, float minFactor = 0.1f) =>
        new WarmupThenDecay(peak, warmupSteps, totalSteps, minFactor, cosine: true);

    /// <summary>Warm up linearly from 0 to the peak, then a straight line down to <paramref name="minFactor"/> × peak at the last step.</summary>
    public static LRSchedule WarmupLinear(float peak, int warmupSteps, int totalSteps, float minFactor = 0.1f) =>
        new WarmupThenDecay(peak, warmupSteps, totalSteps, minFactor, cosine: false);

    /// <summary>A constant learning rate: what the M3 and M5 experiments used.</summary>
    public static LRSchedule Constant(float peak) => new WarmupThenDecay(peak, 0, 1, 1f, cosine: false);

    /// <summary>
    /// Linear warmup followed by a cosine or a straight line. Why warm up at all: at step 0 the model is random
    /// and the gradients are large and badly conditioned; Adam's second-moment estimates are still empty. A few
    /// hundred small steps let those averages fill before the full learning rate arrives. Why decay: towards
    /// the end, smaller steps settle into the minimum instead of bouncing around it.
    /// </summary>
    private sealed class WarmupThenDecay(float peak, int warmup, int total, float minFactor, bool cosine) : LRSchedule
    {
        public override float LearningRate(int step)
        {
            if (warmup > 0 && step < warmup)
            {
                return peak * (step + 1) / warmup;   // never exactly 0: the first step must move
            }

            var decaySteps = Math.Max(1, total - warmup);
            var progress = Math.Clamp(step - warmup, 0, decaySteps) / (float)decaySteps;
            var factor = cosine
                ? minFactor + (1f - minFactor) * 0.5f * (1f + MathF.Cos(MathF.PI * progress))
                : minFactor + (1f - minFactor) * (1f - progress);
            return peak * factor;
        }
    }
}
