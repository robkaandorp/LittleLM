namespace LittleLM.Core;

/// <summary>
/// Differentiable functions used by neural networks: activations, layer normalisation and the
/// cross-entropy loss. Each one is a forward pass plus its derivative, verified against a
/// numerical gradient in <c>GradientCheckTests</c>.
/// </summary>
public static class Functions
{
    /// <summary>
    /// Rectified linear unit: <c>max(0, x)</c>. The gradient is 1 where x is positive, 0 elsewhere.
    /// </summary>
    public static Tensor Relu(Tensor x)
    {
        var result = new Tensor(x.Shape.ToArray());
        for (var i = 0; i < x.Length; i++)
        {
            result.Data[i] = MathF.Max(0f, x.Data[i]);
        }

        return Tensor.Track(result, [x], static (self, xx) =>
        {
            var g = self.Grad!;
            var dx = new Tensor(xx.Shape.ToArray());
            for (var i = 0; i < xx.Length; i++)
            {
                dx.Data[i] = xx.Data[i] > 0f ? g.Data[i] : 0f;
            }

            xx.AddGrad(dx);
        });
    }

    /// <summary>Hyperbolic tangent, in (−1, 1). Derivative: <c>1 − tanh²(x)</c>.</summary>
    public static Tensor Tanh(Tensor x)
    {
        var result = new Tensor(x.Shape.ToArray());
        for (var i = 0; i < x.Length; i++)
        {
            result.Data[i] = MathF.Tanh(x.Data[i]);
        }

        return Tensor.Track(result, [x], static (self, xx) => xx.AddGrad(self.Grad! * (self * self * -1f + 1f)));
    }

    /// <summary>Exponential. Derivative: <c>exp(x)</c> — the output itself.</summary>
    public static Tensor Exp(Tensor x)
    {
        var result = new Tensor(x.Shape.ToArray());
        for (var i = 0; i < x.Length; i++)
        {
            result.Data[i] = MathF.Exp(x.Data[i]);
        }

        return Tensor.Track(result, [x], static (self, xx) => xx.AddGrad(self.Grad! * self));
    }

    /// <summary>Natural logarithm. Derivative: <c>1/x</c>.</summary>
    public static Tensor Log(Tensor x)
    {
        var result = new Tensor(x.Shape.ToArray());
        for (var i = 0; i < x.Length; i++)
        {
            result.Data[i] = MathF.Log(x.Data[i]);
        }

        return Tensor.Track(result, [x], static (self, xx) => xx.AddGrad(self.Grad! / xx));
    }

    /// <summary>Logistic sigmoid <c>1 / (1 + e^{−x})</c>, composed from the primitives above.</summary>
    public static Tensor Sigmoid(Tensor x)
    {
        var ones = Tensor.Ones(x.Shape.ToArray());
        return ones / (Exp(x * -1f) + 1f);
    }

    /// <summary>
    /// GELU, the smooth activation used in GPT models, in the tanh form from the GPT-2 paper:
    /// <c>½·x·(1 + tanh(√(2/π)·(x + 0.044715·x³)))</c>.
    /// </summary>
    /// <remarks>
    /// Written as a composition of tracked operations, so its derivative comes for free from the
    /// chain rule — no hand-derived formula to get wrong. This is the autograd engine's whole point.
    /// </remarks>
    public static Tensor Gelu(Tensor x)
    {
        const float c = 0.7978845608028654f;   // √(2/π)
        var inner = (x + x * x * x * 0.044715f) * c;
        return x * 0.5f * (Tanh(inner) + 1f);
    }

    /// <summary>
    /// GELU in its exact form: <c>½·x·(1 + erf(x/√2))</c>. This is what <c>torch.nn.GELU()</c> uses
    /// by default; nanoGPT imports need it because their activations were computed with erf, not with
    /// GPT-2's tanh approximation above.
    /// </summary>
    /// <remarks>
    /// The error function has no elementary closed form, so the forward pass uses the standard
    /// Abramowitz–Stegun 7.1.26 rational approximation (maximum absolute error about 1.5e-7).
    /// Its derivative is elementary: <c>d/dx erf(x) = 2/√π · exp(−x²)</c>, so the backward pass is
    /// exact for the exact formula rather than a numerical derivative.
    /// </remarks>
    public static Tensor GeluExact(Tensor x)
    {
        var erf = Erf(x * (1f / MathF.Sqrt(2f)));
        return x * 0.5f * (erf + 1f);
    }

    private static Tensor Erf(Tensor x)
    {
        var result = new Tensor(x.Shape.ToArray());
        for (var i = 0; i < x.Length; i++)
        {
            result.Data[i] = ErfScalar(x.Data[i]);
        }

        return Tensor.Track(result, [x], static (self, xx) =>
        {
            // d/dx erf(x) = (2/√π)·exp(−x²). Keeping this as its own tracked operation means
            // the rest of the model's backward pass is the ordinary chain rule.
            var derivative = new Tensor(xx.Shape.ToArray());
            var scale = 2f / MathF.Sqrt(MathF.PI);
            for (var i = 0; i < xx.Length; i++)
            {
                derivative.Data[i] = self.Grad!.Data[i] * scale * MathF.Exp(-xx.Data[i] * xx.Data[i]);
            }

            xx.AddGrad(derivative);
        });
    }

    private static float ErfScalar(float x)
    {
        // Abramowitz & Stegun 7.1.26: erf(x) ≈ 1 − (((((a5·t + a4)·t) + a3)·t + a2)·t + a1)·t·e^(−x²),
        // t = 1/(1 + p·|x|). The sign is restored afterwards; the polynomial itself is even.
        const float p = 0.3275911f;
        const float a1 = 0.254829592f;
        const float a2 = -0.284496736f;
        const float a3 = 1.421413741f;
        const float a4 = -1.453152027f;
        const float a5 = 1.061405429f;

        var sign = x < 0f ? -1f : 1f;
        var ax = MathF.Abs(x);
        var t = 1f / (1f + p * ax);
        var polynomial = (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t;
        return sign * (1f - polynomial * MathF.Exp(-ax * ax));
    }

    /// <summary>
    /// Layer normalisation over the last axis:
    /// <c>y = γ·(x − μ)/√(σ² + ε) + β</c>, with μ and σ² computed per row.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Each row is standardised to zero mean and unit variance, then scaled and shifted by the
    /// learned <paramref name="gamma"/> and <paramref name="beta"/>. It keeps activations in a
    /// healthy range so that deep stacks remain trainable.
    /// </para>
    /// <para>
    /// <b>Backward pass.</b> With <c>x̂ = (x − μ)/√(σ² + ε)</c> and <c>ĝ = g·γ</c>, the standard
    /// two-term formula per row is <c>∂L/∂x = (1/d)·(1/σ̂)·(ĝ − mean(ĝ) − x̂·mean(ĝ·x̂))</c>.
    /// The two subtraction terms are the derivatives of μ and σ² — each x_i influences every
    /// output through the mean and the variance, not just through its own position.
    /// </para>
    /// </remarks>
    public static Tensor LayerNorm(Tensor x, Tensor gamma, Tensor beta, float eps = 1e-5f)
    {
        var d = x.Cols;
        if (gamma.Shape.Length != 1 || beta.Shape.Length != 1 || gamma.Length != d || beta.Length != d)
        {
            throw new ShapeException(
                $"LayerNorm: gamma and beta must be vectors of length {d}; got {Format.Shape(gamma.Shape)} and {Format.Shape(beta.Shape)}.");
        }

        var rows = x.RowCount;
        var y = new Tensor(x.Shape.ToArray());
        var xhat = new Tensor(x.Shape.ToArray());   // normalised values, needed by the backward pass
        var invStd = new float[rows];

        for (var r = 0; r < rows; r++)
        {
            var start = r * d;
            var mean = 0f;
            for (var j = 0; j < d; j++)
            {
                mean += x.Data[start + j];
            }

            mean /= d;

            var varSum = 0f;
            for (var j = 0; j < d; j++)
            {
                var diff = x.Data[start + j] - mean;
                varSum += diff * diff;
            }

            invStd[r] = 1f / MathF.Sqrt(varSum / d + eps);
            for (var j = 0; j < d; j++)
            {
                var v = (x.Data[start + j] - mean) * invStd[r];
                xhat.Data[start + j] = v;
                y.Data[start + j] = v * gamma.Data[j] + beta.Data[j];
            }
        }

        return Tensor.Track(y, [x, gamma, beta], (self, xx, g, b) =>
        {
            var grad = self.Grad!;
            var dx = new Tensor(xx.Shape.ToArray());
            var dGamma = new float[d];
            var dBeta = new float[d];

            for (var r = 0; r < rows; r++)
            {
                var start = r * d;
                var s1 = 0f;
                var s2 = 0f;
                for (var j = 0; j < d; j++)
                {
                    var ghat = grad.Data[start + j] * g.Data[j];
                    s1 += ghat;
                    s2 += ghat * xhat.Data[start + j];
                }

                s1 /= d;
                s2 /= d;

                for (var j = 0; j < d; j++)
                {
                    var ghat = grad.Data[start + j] * g.Data[j];
                    dx.Data[start + j] = invStd[r] * (ghat - s1 - xhat.Data[start + j] * s2);
                    dGamma[j] += grad.Data[start + j] * xhat.Data[start + j];
                    dBeta[j] += grad.Data[start + j];
                }
            }

            xx.AddGrad(dx);
            g.AddGrad(new Tensor([d], dGamma));
            b.AddGrad(new Tensor([d], dBeta));
        });
    }

    /// <summary>
    /// Mean cross-entropy of a batch of logits against integer targets: the loss a language
    /// model is trained on. <c>L = −(1/N) Σₙ log softmax(logitsₙ)[targetₙ]</c>.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <paramref name="logits"/> has shape <c>[…, vocab]</c>; every last-axis slice is one
    /// prediction and <paramref name="targets"/> holds one vocabulary index per slice.
    /// </para>
    /// <para>
    /// The probability is computed as <c>exp(x_t − logsumexp(x))</c> — the log-sum-exp trick,
    /// which is the softmax's max-subtraction in logarithmic form — so the loss is exact and
    /// stable even for extreme logits.
    /// </para>
    /// <para>
    /// <b>Backward pass.</b> For the cross-entropy of a softmax, the gradient is strikingly
    /// simple: <c>∂L/∂logits = (softmax(logits) − onehot(target)) / N</c>. The model's
    /// probability for the correct token minus 1 — everything else falls away.
    /// </para>
    /// </remarks>
    public static Tensor CrossEntropyLoss(Tensor logits, int[] targets)
    {
        var vocab = logits.Cols;
        var rows = logits.RowCount;
        if (targets.Length != rows)
        {
            throw new ShapeException(
                $"CrossEntropyLoss: {rows} predictions but {targets.Length} targets.");
        }

        var lossSum = 0f;
        var probs = new Tensor(logits.Shape.ToArray());
        for (var r = 0; r < rows; r++)
        {
            var target = targets[r];
            if ((uint)target >= (uint)vocab)
            {
                throw new ShapeException($"CrossEntropyLoss: target {target} is outside a vocabulary of {vocab}.");
            }

            var start = r * vocab;
            var max = float.NegativeInfinity;
            for (var j = 0; j < vocab; j++)
            {
                if (logits.Data[start + j] > max)
                {
                    max = logits.Data[start + j];
                }
            }

            var sumExp = 0f;
            for (var j = 0; j < vocab; j++)
            {
                var e = MathF.Exp(logits.Data[start + j] - max);
                probs.Data[start + j] = e;
                sumExp += e;
            }

            var logSumExp = MathF.Log(sumExp) + max;
            for (var j = 0; j < vocab; j++)
            {
                probs.Data[start + j] /= sumExp;
            }

            lossSum += -(logits.Data[start + target] - logSumExp);
        }

        var loss = new Tensor([1], [lossSum / rows]);

        return Tensor.Track(loss, [logits], (self, xx) =>
        {
            var scale = self.Grad![0] / rows;
            var dx = new Tensor(xx.Shape.ToArray());
            for (var r = 0; r < rows; r++)
            {
                var start = r * vocab;
                for (var j = 0; j < vocab; j++)
                {
                    dx.Data[start + j] = probs.Data[start + j] * scale;
                }

                dx.Data[start + targets[r]] -= scale;
            }

            xx.AddGrad(dx);
        });
    }
}
