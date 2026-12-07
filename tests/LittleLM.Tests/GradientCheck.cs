using LittleLM.Core;

namespace LittleLM.Tests;

/// <summary>
/// Numerical gradient checking: compares every autograd gradient with the central-difference
/// estimate <c>(L(θ+h) − L(θ−h)) / 2h</c> computed by evaluating the function twice.
/// </summary>
/// <remarks>
/// <para>
/// A function with a non-scalar output has a Jacobian, not a gradient. To check all of it at once,
/// the output is dotted with a fixed random vector w, so the scalar loss is <c>L = Σ w·f(x)</c>
/// and the gradient of x is <c>Jᵀw</c> — every column of the Jacobian contributes.
/// </para>
/// <para>
/// <b>Tolerance.</b> In 32-bit floats a central difference is only accurate to about
/// <c>ε/h ≈ 1e-7/1e-2 ≈ 1e-5</c> from rounding and <c>h²·f'''/6 ≈ 1e-5</c> from truncation, and
/// the forward sums add a few ulps of their own. We use <c>h = 1e-2</c> and accept an absolute
/// error of 2e-3 on values of order 1 — far tighter than any real bug (a wrong derivative is
/// usually off by 100%), yet honest about float32. The same compromise is made by every ML
/// framework's gradient checker.
/// </para>
/// </remarks>
internal static class GradientCheck
{
    private const float H = 1e-2f;
    private const float Tolerance = 2e-3f;

    /// <summary>
    /// Checks the gradients of every element of every input to <paramref name="f"/>.
    /// The inputs are modified in place (perturbed and restored) and left with their analytic gradients.
    /// </summary>
    public static void Check(Func<Tensor[], Tensor> f, params Tensor[] inputs) => Check(() => f(inputs), inputs);

    /// <summary>
    /// Checks the gradients of every parameter of <paramref name="layer"/> with respect to its output
    /// on <paramref name="x"/>. This is how a layer's *wiring* is verified: a bias that was never added,
    /// or a projection whose gradient never reached it, shows up here and not in a check on the input.
    /// </summary>
    public static void Check(ILayer layer, Tensor x) => Check(() => layer.Forward(x), layer.Parameters().ToArray());

    /// <summary>
    /// Checks the gradients of the given tensors through an arbitrary computation, e.g. a whole model's loss.
    /// <paramref name="tolerance"/> overrides the default absolute error for compositions where the fixed step
    /// is coarse relative to the parameters' scale (document the reason at the call site).
    /// </summary>
    public static void Check(float tolerance, Func<Tensor> f, params Tensor[] inputs) => Check(tolerance, f, (ReadOnlySpan<Tensor>)inputs);

    private static void Check(Func<Tensor> f, Tensor[] inputs) => Check(Tolerance, f, (ReadOnlySpan<Tensor>)inputs);

    private static void Check(float tolerance, Func<Tensor> f, ReadOnlySpan<Tensor> inputs)
    {
        foreach (var input in inputs)
        {
            input.RequireGrad();
            input.ZeroGrad();
        }

        // Analytic gradients: run the function, contract the output with a fixed random vector, backpropagate.
        var output = f();
        var weights = Tensor.Random(output.Shape.ToArray(), new Random(1234));
        var loss = (output * weights).Sum();
        loss.Backward();

        foreach (var input in inputs)
        {
            Assert.NotNull(input.Grad);
            for (var i = 0; i < input.Length; i++)
            {
                var original = input.Data[i];

                input.Data[i] = original + H;
                var plus = Loss(f, weights);
                input.Data[i] = original - H;
                var minus = Loss(f, weights);
                input.Data[i] = original;

                var numerical = (plus - minus) / (2f * H);
                var analytic = input.Grad.Data[i];
                var error = MathF.Abs(numerical - analytic);

                Assert.True(
                    error <= tolerance,
                    $"{input.Describe()}[{i}]: autograd {analytic:G6}, numerical {numerical:G6}, error {error:G3} exceeds {tolerance}");
            }
        }
    }

    private static float Loss(Func<Tensor> f, Tensor weights)
    {
        using var _ = GradMode.NoGrad();
        return ((f() * weights).Sum())[0];
    }

    /// <summary>A fresh seeded random tensor of the given shape.</summary>
    public static Tensor Random(int[] shape, int seed, float scale = 1f) => Tensor.Random(shape, new Random(seed), scale);
}
