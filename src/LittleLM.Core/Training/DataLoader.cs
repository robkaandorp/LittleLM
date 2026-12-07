namespace LittleLM.Core;

/// <summary>
/// A batch of training examples: <see cref="Inputs"/> are token IDs of shape <c>[batch, context]</c>, and
/// <see cref="Targets"/> the token that follows each one — the same window of text shifted left by one
/// position, so every position is a prediction (see <see cref="DataLoader"/>).
/// </summary>
/// <param name="Inputs">Row-major token IDs: <c>Inputs[b·Context + t]</c> is the token at position t of row b.</param>
/// <param name="Targets"><c>Targets[b·Context + t]</c> is the token that should come after it: the window has
/// context + 1 tokens, the first context are the input and the last context are the targets.</param>
public readonly record struct Batch(int[] Inputs, int[] Targets, int BatchSize, int Context)
{
    /// <summary>The number of positions at which a prediction is made and scored: one per input token.</summary>
    public int Positions => BatchSize * Context;
}

/// <summary>
/// Produces training batches from a token stream: random windows of <c>context + 1</c> tokens, presented as
/// (input, next-token) pairs.
/// </summary>
/// <remarks>
/// <para>
/// A language model is trained on *every* position of a window at once: for the window <c>t₀ … t_T</c> the input is
/// <c>t₀ … t_T₋₁</c> and the target at position i is <c>t_i+1</c>. One window therefore yields T predictions — the
/// Transformer trains on all of them in parallel, which is the "parallel training" half of the asymmetry noted
/// in design §4.2. (The model itself scores all T positions, including the last, whose target the batch cannot know;
/// <see cref="Gpt.NextTokenLoss"/> only counts the T − 1 positions that have one.)
/// </para>
/// <para>
/// <b>Train/validation split.</b> The text is cut at a fraction: the first part is trained on, the last part is only
/// *measured* on. A validation loss that is much higher than the training loss means the model is memorising the
/// training text instead of learning the language (overfitting); a validation loss that stops improving while the
/// training loss keeps falling is the signal to stop training.
/// </para>
/// </remarks>
public sealed class DataLoader
{
    private readonly int[] _data;
    private readonly Random _random;
    private readonly int _trainEnd;
    private readonly int[] _validationStarts;

    public int Context { get; }

    public int BatchSize { get; }

    /// <summary>Index of the first token that is never trained on.</summary>
    public int TrainEnd => _trainEnd;

    /// <summary>Number of tokens never trained on.</summary>
    public int ValidationTokens => _data.Length - _trainEnd;

    /// <param name="data">The whole corpus as token IDs (row-major, one long stream).</param>
    /// <param name="trainFraction">The fraction of the corpus used for training; the rest is validation (default 0.9).</param>
    public DataLoader(int[] data, int context, int batchSize, Random random, float trainFraction = 0.9f)
    {
        // One training window (context + 1 tokens before the split) and one validation window after it.
        if (context < 1 || batchSize < 1 || trainFraction is <= 0f or >= 1f)
        {
            throw new ArgumentException($"DataLoader needs a context, a batch and a train fraction in (0, 1); got context {context}, batch {batchSize}, fraction {trainFraction}.");
        }

        if (data.Length < 2 * context + 2)
        {
            throw new ArgumentException($"A corpus of {data.Length} tokens is too short for a context of {context}: one training and one validation window need {2 * context + 2}.");
        }

        _data = data;
        Context = context;
        BatchSize = batchSize;
        _random = random;
        _trainEnd = Math.Max(context + 1, (int)(data.Length * trainFraction));
        _trainEnd = Math.Min(_trainEnd, data.Length - context - 1);

        // The validation windows tile the held-out text without gaps: the same set every time, so validation
        // losses are comparable across steps.
        var starts = new List<int>();
        for (var start = _trainEnd; start + context + 1 <= data.Length; start += context)
        {
            starts.Add(start);
        }

        _validationStarts = starts.ToArray();
    }

    /// <summary>
    /// A random training batch: <see cref="BatchSize"/> windows starting at random positions in the training text.
    /// </summary>
    public Batch NextBatch()
    {
        var inputs = new int[BatchSize * Context];
        var targets = new int[BatchSize * Context];
        var highestStart = _trainEnd - Context - 1;   // the window's last target must still be training text
        for (var b = 0; b < BatchSize; b++)
        {
            var start = _random.Next(highestStart + 1);
            CopyWindow(start, b, inputs, targets);
        }

        return new Batch(inputs, targets, BatchSize, Context);
    }

    /// <summary>
    /// The validation batches in a fixed order, covering the held-out text end to end. With a batch size that
    /// does not divide the number of windows the last batch is smaller.
    /// </summary>
    public IEnumerable<Batch> ValidationBatches()
    {
        for (var i = 0; i < _validationStarts.Length; i += BatchSize)
        {
            var count = Math.Min(BatchSize, _validationStarts.Length - i);
            var inputs = new int[count * Context];
            var targets = new int[count * Context];
            for (var b = 0; b < count; b++)
            {
                CopyWindow(_validationStarts[i + b], b, inputs, targets);
            }

            yield return new Batch(inputs, targets, count, Context);
        }
    }

    private void CopyWindow(int start, int row, int[] inputs, int[] targets)
    {
        Array.Copy(_data, start, inputs, row * Context, Context);
        Array.Copy(_data, start + 1, targets, row * Context, Context);
    }
}

/// <summary>
/// Baselines a language model must beat, computed from token frequencies alone.
/// </summary>
public static class Baselines
{
    /// <summary>
    /// The cross-entropy of predicting every token from the training text's overall frequencies — a model that
    /// knows how common each symbol is but nothing about order. A trained model whose validation loss is not
    /// below this has learned nothing about *sequences*.
    /// </summary>
    public static float UnigramLoss(int[] train, int[] validation, int vocabSize)
    {
        var counts = new double[vocabSize];
        var total = 0.0;
        foreach (var t in train)
        {
            counts[t]++;
            total++;
        }

        var loss = 0.0;
        foreach (var t in validation)
        {
            var probability = (counts[t] + 0.5) / (total + 0.5 * vocabSize);   // Laplace-smoothed: no token is impossible
            loss -= Math.Log(probability);
        }

        return (float)(loss / validation.Length);
    }

    /// <summary>
    /// The cross-entropy of predicting each token from the frequency of what followed its predecessor in the
    /// training text — a model that knows the previous symbol and nothing else. A bigram table has no parameters
    /// to learn by gradient descent and is still a strong baseline for a small Transformer to beat.
    /// </summary>
    public static float BigramLoss(int[] train, int[] validation, int vocabSize)
    {
        var counts = new double[vocabSize * vocabSize];
        var rowTotals = new double[vocabSize];
        for (var i = 1; i < train.Length; i++)
        {
            counts[train[i - 1] * vocabSize + train[i]]++;
            rowTotals[train[i - 1]]++;
        }

        var loss = 0.0;
        for (var i = 1; i < validation.Length; i++)
        {
            var previous = validation[i - 1];
            var probability = (counts[previous * vocabSize + validation[i]] + 0.5) / (rowTotals[previous] + 0.5 * vocabSize);
            loss -= Math.Log(probability);
        }

        return (float)(loss / (validation.Length - 1));
    }
}
