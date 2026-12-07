namespace LittleLM.Core;

/// <summary>
/// Base class for optimisers. An optimiser holds the parameters, zeroes their gradients and takes
/// a step along them.
/// </summary>
public abstract class Optimizer
{
    protected Optimizer(IEnumerable<Tensor> parameters)
    {
        Parameters = parameters.ToList();
        foreach (var p in Parameters)
        {
            if (!p.RequiresGrad)
            {
                throw new ArgumentException("Optimizer parameters must have RequireGrad() set.");
            }
        }
    }

    public IReadOnlyList<Tensor> Parameters { get; }

    /// <summary>Step size. A schedule may change it before every step; see <see cref="SetLearningRate"/>.</summary>
    public float LearningRate { get; set; }

    /// <summary>Clears every parameter's gradient. Call before each backward pass.</summary>
    public virtual void ZeroGrad()
    {
        foreach (var p in Parameters)
        {
            p.ZeroGrad();
        }
    }

    /// <summary>
    /// Updates every parameter from its gradient. A parameter without a gradient (not used by the loss, or
    /// <see cref="ZeroGrad"/> without a following <c>Backward()</c>) is an error, never a silent skip.
    /// </summary>
    public abstract void Step();

    /// <summary>Sets the learning rate, as a schedule does before each step.</summary>
    public void SetLearningRate(float learningRate) => LearningRate = learningRate;

    /// <summary>The gradient of a parameter, or an exception explaining why there is none.</summary>
    protected float[] RequireGrad(Tensor p) => p.Grad?.Data ?? throw new InvalidOperationException(
        $"A parameter has no gradient at Step(); it is not used by the loss, or ZeroGrad/Backward were not run.");
}

/// <summary>
/// Stochastic gradient descent: <c>θ ← θ − lr·∇L</c>. The oldest and simplest optimiser.
/// </summary>
public sealed class Sgd : Optimizer
{
    public Sgd(IEnumerable<Tensor> parameters, float learningRate) : base(parameters)
    {
        LearningRate = learningRate;
    }

    public override void Step()
    {
        foreach (var p in Parameters)
        {
            var g = RequireGrad(p);
            var d = p.Data;
            for (var i = 0; i < d.Length; i++)
            {
                d[i] -= LearningRate * g[i];
            }
        }
    }
}

/// <summary>
/// AdamW: Adam (adaptive moments) with decoupled weight decay — the optimiser GPT-2, GPT-3 and most
/// Transformers since are trained with.
/// </summary>
/// <remarks>
/// <para>
/// <b>Adam.</b> Plain SGD steps by the gradient, so a parameter moves in proportion to the raw size of its own
/// gradient, and those sizes differ wildly between a layer-norm shift and an embedding row. Adam keeps two
/// running averages per parameter: <c>m</c>, an exponentially decayed mean of the gradient (momentum), and
/// <c>v</c>, an exponentially decayed mean of the *squared* gradient. The step is <c>lr · m̂ / (√v̂ + ε)</c>:
/// dividing by the typical recent size of the gradient makes every step roughly <c>lr</c> in magnitude whatever
/// the gradient's scale — a direction that is consistent across steps moves, a noisy one averages out.
/// The hats are bias corrections: after few steps the averages have seen only a few gradients and are too
/// small, so they are divided by <c>1 − βᵗ</c>.
/// </para>
/// <para>
/// <b>The W: decoupled weight decay.</b> Weight decay pulls every weight towards zero, <c>θ ← θ − lr·λ·θ</c>,
/// which discourages the large weights that fit noise. In plain Adam with L2 regularisation the decay went
/// through the same normalisation as the gradient, so the regularisation depended on the gradient's history.
/// AdamW (Loshchilov &amp; Hutter, 2017) applies it directly, outside the adaptive scaling — "decoupled".
/// By default only tensors of rank ≥ 2 are decayed (weight matrices, embedding tables), not biases or
/// layer-norm parameters: the GPT-2 / nanoGPT convention.
/// </para>
/// <para>
/// <b>Why GPT's β₂ = 0.95</b> instead of Adam's original 0.999: a shorter memory of the squared gradient reacts
/// faster to a loss landscape that changes as the model learns; large language model training found it more stable.
/// </para>
/// </remarks>
public sealed class AdamW : Optimizer
{
    private sealed class Moment(int length)
    {
        public readonly float[] M = new float[length];
        public readonly float[] V = new float[length];
    }

    private readonly Dictionary<Tensor, Moment> _moments = new();
    private readonly float _beta1;
    private readonly float _beta2;
    private readonly float _eps;
    private readonly float _weightDecay;
    private readonly Func<Tensor, bool> _decay;

    /// <param name="weightDecay">Decay factor λ per step (nanoGPT and GPT-2 style training use 0.1).</param>
    /// <param name="decay">Receives a parameter and decides whether its weights decay. Default: every tensor of rank ≥ 2.</param>
    public AdamW(
        IEnumerable<Tensor> parameters,
        float learningRate,
        float beta1 = 0.9f,
        float beta2 = 0.95f,
        float eps = 1e-8f,
        float weightDecay = 0.1f,
        Func<Tensor, bool>? decay = null)
        : base(parameters)
    {
        LearningRate = learningRate;
        _beta1 = beta1;
        _beta2 = beta2;
        _eps = eps;
        _weightDecay = weightDecay;
        _decay = decay ?? (p => p.Rank >= 2);
    }

    /// <summary>How many steps have been taken; the bias correction grows with this.</summary>
    public int Steps => _steps;

    private int _steps;

    public override void Step()
    {
        _steps++;
        var biasM = 1f - MathF.Pow(_beta1, _steps);
        var biasV = 1f - MathF.Pow(_beta2, _steps);
        foreach (var p in Parameters)
        {
            var g = RequireGrad(p);
            var d = p.Data;
            if (!_moments.TryGetValue(p, out var moment))
            {
                moment = new Moment(d.Length);
                _moments[p] = moment;
            }

            var m = moment.M;
            var v = moment.V;
            var decay = _decay(p) ? _weightDecay * LearningRate : 0f;
            for (var i = 0; i < d.Length; i++)
            {
                m[i] = _beta1 * m[i] + (1f - _beta1) * g[i];
                v[i] = _beta2 * v[i] + (1f - _beta2) * g[i] * g[i];
                var mHat = m[i] / biasM;
                var vHat = v[i] / biasV;
                d[i] -= LearningRate * (mHat / (MathF.Sqrt(vHat) + _eps)) + decay * d[i];
            }
        }
    }
}

