namespace LittleLM.Core;

/// <summary>
/// How adventurous generation is. All three knobs change *which* token is picked from a distribution, never
/// the distribution's model: see <see cref="Sampler"/>.
/// </summary>
/// <param name="Temperature">
/// Divisor applied to the logits before the softmax. 1 is the model's own distribution; lower sharpens it
/// towards the most likely token, higher flattens it; 0 (or below) is greedy decoding.
/// </param>
/// <param name="TopK">Keep only the <c>k</c> highest-scoring tokens; null or 0 keeps them all.</param>
/// <param name="TopP">Nucleus sampling: keep the smallest set of most likely tokens whose probability sums to
/// <c>p</c> or more (the "nucleus"); null (or 0 or less, or 1 or more) keeps everything the top-k left.</param>
public readonly record struct SamplingOptions(float Temperature = 1f, int? TopK = null, float? TopP = null)
{
    /// <summary>
    /// The options with every knob left alone. Written out because <c>new SamplingOptions()</c> on a struct
    /// without a parameterless constructor is <c>default</c> — a temperature of 0, i.e. greedy — rather than the
    /// primary constructor's defaults. (It took three failing hand-computed tests to notice.)
    /// </summary>
    public SamplingOptions() : this(Temperature: 1f)
    {
    }

    /// <summary>Always the single most likely token, whatever the model's other scores are.</summary>
    public static SamplingOptions Greedy { get; } = new(Temperature: 0f);
}

/// <summary>
/// Turns one position's logits into a probability distribution and draws a token from it: the last two
/// lines of design §4.2 (<c>p := softmax(logits / temperature)</c>, <c>next := sample(p)</c>) with the two
/// filters — top-k and nucleus — that production models use.
/// </summary>
/// <remarks>
/// <para>
/// <b>Order of operations</b> (D-039): scale by the temperature, cut to the top k, softmax, then cut to the
/// nucleus and renormalise. Top-k works on scores because a logit cut is a probability cut by a different
/// name, and doing it before the softmax avoids computing exponentials for tokens that are about to be
/// thrown away. The nucleus needs *probabilities*, so it has to come after.
/// </para>
/// <para>
/// <b>Why filter at all.</b> A character model trained for a few hundred steps assigns a little probability
/// to every symbol of the vocabulary. Sampling from that full distribution picks a rare token with a small
/// but real chance, and rare tokens are mostly wrong: a stray <c>'Z'</c> in the middle of a word, a quote
/// mark that is never closed. Top-k and the nucleus both remove the long tail; they differ in whether the
/// cut is fixed (the best 40, however unlikely those 40 are) or adaptive (enough tokens to cover 95 % of
/// the probability, however many that is).
/// </para>
/// </remarks>
public static class Sampler
{
    /// <summary>The index of the largest score; the first one when several are equal.</summary>
    public static int ArgMax(ReadOnlySpan<float> scores)
    {
        if (scores.Length == 0)
        {
            throw new ArgumentException("ArgMax needs at least one score.");
        }

        var best = 0;
        for (var i = 1; i < scores.Length; i++)
        {
            if (scores[i] > scores[best])
            {
                best = i;
            }
        }

        return best;
    }

    /// <summary>
    /// The distribution a token is drawn from: the logits under <paramref name="options"/>, filtered, as
    /// probabilities that sum to 1. With a temperature of 0 the result is a 1 on the arg-max and 0 elsewhere.
    /// </summary>
    public static float[] Probabilities(ReadOnlySpan<float> logits, SamplingOptions options)
    {
        if (logits.Length == 0)
        {
            throw new ArgumentException("Probabilities needs at least one logit.");
        }

        if (options.Temperature <= 0f)
        {
            var greedy = new float[logits.Length];
            greedy[ArgMax(logits)] = 1f;
            return greedy;
        }

        // 1. Temperature and top-k. A cut on scores before the softmax is a cut on probabilities by another
        //    name (the softmax is monotone), and it avoids exponentials for tokens about to be thrown away.
        //    Cut tokens are set to −∞, which the softmax turns into exactly 0, so every index keeps its place.
        //    Ties are broken by index, so "top k" is always exactly k tokens.
        var scores = logits.ToArray();   // a copy: the orderings below are lambdas, and a span cannot be captured by one
        var scaled = new float[scores.Length];
        var topK = options.TopK ?? 0;
        if (topK > 0 && topK < scores.Length)
        {
            var cut = Enumerable.Range(0, scores.Length).OrderByDescending(i => scores[i]).ThenBy(i => i).Skip(topK);
            foreach (var i in cut)
            {
                scaled[i] = float.NegativeInfinity;
            }
        }

        for (var i = 0; i < logits.Length; i++)
        {
            if (scaled[i] > float.NegativeInfinity)
            {
                scaled[i] = scores[i] / options.Temperature;
            }
        }

        // 2. softmax, numerically stable: subtract the maximum, so the largest exponent is 0.
        var max = float.NegativeInfinity;
        foreach (var v in scaled)
        {
            if (v > max)
            {
                max = v;
            }
        }

        var probabilities = new float[logits.Length];
        var sum = 0d;
        for (var i = 0; i < scaled.Length; i++)
        {
            var e = float.IsFinite(scaled[i]) ? MathF.Exp(scaled[i] - max) : 0f;
            probabilities[i] = e;
            sum += e;
        }

        for (var i = 0; i < probabilities.Length; i++)
        {
            probabilities[i] /= (float)sum;
        }


        // 3. nucleus: walk the probabilities from the most likely down and keep the smallest set whose sum
        //    reaches top-p. A token that lands exactly on p is the last one kept; the set is never empty.
        var topP = options.TopP;
        if (topP is > 0f && topP < 1f)
        {
            var order = Enumerable.Range(0, probabilities.Length).OrderByDescending(i => probabilities[i]).ThenBy(i => i);
            var kept = 0;
            var total = 0d;
            foreach (var i in order)
            {
                total += probabilities[i];
                kept++;
                if (total >= topP)
                {
                    break;
                }
            }

            var nucleus = new float[probabilities.Length];
            var nucleusSum = 0d;
            foreach (var i in order.Take(kept))
            {
                nucleus[i] = probabilities[i];
                nucleusSum += probabilities[i];
            }

            for (var i = 0; i < nucleus.Length; i++)
            {
                nucleus[i] /= (float)nucleusSum;
            }

            return nucleus;
        }


        return probabilities;
    }

    /// <summary>
    /// Draws one index from <paramref name="probabilities"/>: a uniform random number in [0, 1) lands in
    /// the interval of exactly one token. The last index with non-zero probability is the fallback, so
    /// that rounding never falls off the end.
    /// </summary>
    public static int Draw(ReadOnlySpan<float> probabilities, Random random)
    {
        if (probabilities.Length == 0)
        {
            throw new ArgumentException("Draw needs a distribution.");
        }

        var pick = random.NextDouble();
        var cumulative = 0d;
        var last = -1;
        for (var i = 0; i < probabilities.Length; i++)
        {
            if (probabilities[i] > 0f)
            {
                last = i;
            }

            cumulative += probabilities[i];
            if (pick < cumulative)
            {
                return i;
            }
        }

        return last >= 0 ? last : throw new ArgumentException("The distribution has no token with a probability above zero.");
    }
}
