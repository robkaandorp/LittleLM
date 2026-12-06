namespace LittleLM.Core;

/// <summary>Weight initialisation. Small details here decide whether a network trains at all.</summary>
public static class Init
{
    /// <summary>
    /// Gaussian ("normal") noise with mean 0 and standard deviation <paramref name="std"/>, sampled with
    /// the Box–Muller transform from two uniform random numbers.
    /// </summary>
    public static Tensor Normal(int[] shape, Random random, float std)
    {
        var t = new Tensor(shape);
        for (var i = 0; i < t.Length; i += 2)
        {
            var u1 = Math.Max(random.NextDouble(), 1e-12);
            var u2 = random.NextDouble();
            var radius = Math.Sqrt(-2.0 * Math.Log(u1));
            t.Data[i] = (float)(radius * Math.Cos(2.0 * Math.PI * u2)) * std;
            if (i + 1 < t.Length)
            {
                t.Data[i + 1] = (float)(radius * Math.Sin(2.0 * Math.PI * u2)) * std;
            }
        }

        return t;
    }

    /// <summary>
    /// "Xavier"/Glorot initialisation for a weight matrix: <c>std = √(2 / (fanIn + fanOut))</c>.
    /// Keeps activation variance roughly constant across layers for symmetric activations such as tanh.
    /// </summary>
    public static Tensor Xavier(int fanIn, int fanOut, Random random) =>
        Normal([fanIn, fanOut], random, MathF.Sqrt(2f / (fanIn + fanOut)));

    /// <summary>
    /// "Kaiming"/He initialisation for a weight matrix: <c>std = √(2 / fanIn)</c>. Suits ReLU-style
    /// activations, which silence half their inputs on average.
    /// </summary>
    public static Tensor Kaiming(int fanIn, int fanOut, Random random) =>
        Normal([fanIn, fanOut], random, MathF.Sqrt(2f / fanIn));
}
