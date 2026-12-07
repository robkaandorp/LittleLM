namespace LittleLM.Core;

public sealed partial class Tensor
{
    private List<Tensor>? _parents;   // tensors this one was computed from (those that require grad)
    private Action? _backward;        // how to pass this tensor's gradient on to its parents
    private bool _requiresGrad;
    private Tensor? _grad;

    [ThreadStatic]
    private static Dictionary<Tensor, Tensor>? _gradientSink;

    [ThreadStatic]
    private static HashSet<Tensor>? _gradientSinkTouched;

    /// <summary>
    /// Redirects gradients for the tensors in <paramref name="sink"/> into per-slice accumulators.
    /// Used by <see cref="Trainer"/> to make batch parallelism deterministic: each worker writes
    /// only its own tensors, and the trainer merges the slices in order afterwards.
    /// </summary>
    internal static void SetGradientSink(Dictionary<Tensor, Tensor>? sink)
    {
        _gradientSink = sink;
        _gradientSinkTouched = sink is null ? null : new HashSet<Tensor>();
    }

    /// <summary>
    /// Returns the tensors that received a gradient through the current thread's sink since the
    /// last call, and clears the record. The trainer uses this to preserve the optimiser's
    /// "parameter was not used" error instead of turning an absent gradient into zeros.
    /// </summary>
    internal static HashSet<Tensor> TakeGradientSinkTouched()
    {
        var touched = _gradientSinkTouched ?? new HashSet<Tensor>();
        _gradientSinkTouched = new HashSet<Tensor>();
        return touched;
    }

    /// <summary>
    /// Adds <paramref name="g"/> into this tensor's gradient, allocating it on first use.
    /// While a batch is split across workers (see <see cref="Trainer"/>), a thread-local sink
    /// redirects shared parameter gradients into that worker's private accumulator. Otherwise
    /// this is the ordinary in-place accumulation used by every backward pass.
    /// </summary>
    internal void AddGrad(Tensor g)
    {
        if (!_requiresGrad)
        {
            return;
        }

        if (g.Length != Length)
        {
            throw new ShapeException(
                $"Gradient shape {Format.Shape(g.Shape)} does not match tensor shape {Format.Shape(_shape)}.");
        }

        if (_gradientSink is not null && _gradientSink.TryGetValue(this, out var local))
        {
            _gradientSinkTouched?.Add(this);
            var localData = local.Data;
            for (var i = 0; i < Length; i++)
            {
                localData[i] += g.Data[i];
            }

            return;
        }

        if (_grad is null)
        {
            _grad = g.Clone();
            return;
        }

        for (var i = 0; i < Length; i++)
        {
            _grad.Data[i] += g.Data[i];
        }
    }

    /// <summary>
    /// True if gradients with respect to this tensor should be computed. Turned on with
    /// <see cref="RequireGrad"/> for the parameters of a model, and automatically for every
    /// intermediate result computed from them.
    /// </summary>
    public bool RequiresGrad => _requiresGrad;

    /// <summary>
    /// The accumulated gradient ∂L/∂(this tensor), filled in by <see cref="Backward"/>.
    /// <c>null</c> until a backward pass has run (or after <see cref="ZeroGrad"/>).
    /// </summary>
    public Tensor? Grad => _grad;

    /// <summary>Marks this tensor as needing a gradient. Returns itself so it can be used in an initializer.</summary>
    public Tensor RequireGrad()
    {
        _requiresGrad = true;
        return this;
    }

    /// <summary>Clears the accumulated gradient. Called by an optimiser after each update.</summary>
    public void ZeroGrad() => _grad = null;

    /// <summary>
    /// A tensor with the same shape and values but no history: it does not require a gradient
    /// and is not connected to any graph. Used to pull a value out of a training graph.
    /// </summary>
    public Tensor Detach() => new(_shape, Data);

    /// <summary>
    /// Runs reverse-mode automatic differentiation from this tensor (normally the loss).
    /// </summary>
    /// <remarks>
    /// <para>
    /// The seed is the derivative of the loss with respect to itself, 1. A tensor of shape [1]
    /// gets seed <c>[1]</c>; any other shape is treated as if the loss were the sum of its
    /// elements and seeded with ones.
    /// </para>
    /// <para>
    /// The graph is walked in reverse topological order: a node's gradient is complete only
    /// once every consumer of it has contributed, which is exactly what the ordering guarantees.
    /// The traversal is iterative so that very deep graphs (many layers) cannot overflow the stack.
    /// </para>
    /// <para>
    /// Like PyTorch, gradients of <em>leaf</em> tensors (parameters) accumulate across backward
    /// calls until <see cref="ZeroGrad"/> is called, while the gradients of intermediate results
    /// are cleared at the start of every pass so that a second pass repeats the first exactly.
    /// </para>
    /// </remarks>
    public void Backward() => Backward(1f);

    /// <summary>
    /// Backpropagates with a weighted seed. Training uses the fraction of the batch's positions
    /// that this graph represents, so independently sliced backward passes sum to exactly the
    /// gradient of the batch's mean loss (see <see cref="Trainer"/>).
    /// </summary>
    internal void Backward(float seed)
    {
        if (!float.IsFinite(seed))
        {
            throw new ArgumentException($"The backward seed must be finite, got {seed}.", nameof(seed));
        }

        if (!_requiresGrad || _backward is null)
        {
            throw new InvalidOperationException(
                $"{Describe()} has nothing to backpropagate: it is not the result of an operation on a tensor that requires grad. " +
                "Call RequireGrad() on an input first.");
        }

        var order = TopologicalOrder();

        // Intermediate results start every pass with a clean gradient; only leaves keep theirs.
        foreach (var node in order)
        {
            if (node._backward is not null)
            {
                node._grad = null;
            }
        }

        // The seed derivative of the loss with respect to itself: 1 for a plain Backward(); a
        // fraction when a sliced graph contributes to a batch-mean gradient.
        _grad ??= Tensor.Filled(seed, _shape);

        // The backward passes reuse the forward operations (e.g. MatMul's gradient is itself a
        // matmul). Running them under NoGrad keeps those inner computations off the graph.
        using var noGrad = GradMode.NoGrad();

        for (var i = order.Count - 1; i >= 0; i--)
        {
            order[i]._backward?.Invoke();
        }
    }

    /// <summary>
    /// Registers a backward rule on <paramref name="result"/> for a one-input operation.
    /// Does nothing (and allocates nothing) when grad recording is off or no input requires grad.
    /// </summary>
    internal static Tensor Track(Tensor result, ReadOnlySpan<Tensor> inputs, Action<Tensor, Tensor> backward)
    {
        if (!ShouldTrack(inputs))
        {
            return result;
        }

        var captured = inputs.ToArray();   // a span cannot be captured by the lambda below
        result._requiresGrad = true;
        result._parents = TrackedParents(inputs);
        result._backward = () => backward(result, captured[0]);
        return result;
    }

    /// <summary>Registers a backward rule on <paramref name="result"/> for a two-input operation.</summary>
    internal static Tensor Track(Tensor result, ReadOnlySpan<Tensor> inputs, Action<Tensor, Tensor, Tensor> backward)
    {
        if (!ShouldTrack(inputs))
        {
            return result;
        }

        var captured = inputs.ToArray();
        result._requiresGrad = true;
        result._parents = TrackedParents(inputs);
        result._backward = () => backward(result, captured[0], captured[1]);
        return result;
    }

    /// <summary>Registers a backward rule on <paramref name="result"/> for a three-input operation.</summary>
    internal static Tensor Track(Tensor result, ReadOnlySpan<Tensor> inputs, Action<Tensor, Tensor, Tensor, Tensor> backward)
    {
        if (!ShouldTrack(inputs))
        {
            return result;
        }

        var captured = inputs.ToArray();
        result._requiresGrad = true;
        result._parents = TrackedParents(inputs);
        result._backward = () => backward(result, captured[0], captured[1], captured[2]);
        return result;
    }

    private static bool ShouldTrack(ReadOnlySpan<Tensor> inputs)
    {
        if (!GradMode.IsEnabled)
        {
            return false;
        }

        foreach (var input in inputs)
        {
            if (input._requiresGrad)
            {
                return true;
            }
        }

        return false;
    }

    private static List<Tensor> TrackedParents(ReadOnlySpan<Tensor> inputs)
    {
        var parents = new List<Tensor>(inputs.Length);
        foreach (var input in inputs)
        {
            if (input._requiresGrad)
            {
                parents.Add(input);
            }
        }

        return parents;
    }

    /// <summary>Every tensor reachable from this one through parents, ordered so parents come before consumers.</summary>
    private List<Tensor> TopologicalOrder()
    {
        var order = new List<Tensor>();
        var visited = new HashSet<Tensor>();
        var stack = new Stack<(Tensor Node, int NextParent)>();
        visited.Add(this);
        stack.Push((this, 0));

        while (stack.Count > 0)
        {
            var (node, next) = stack.Pop();
            var parents = node._parents;

            if (parents is not null && next < parents.Count)
            {
                // Still has unvisited parents: come back to it after they are done.
                stack.Push((node, next + 1));
                var parent = parents[next];
                if (visited.Add(parent))
                {
                    stack.Push((parent, 0));
                }

                continue;
            }

            order.Add(node);
        }

        return order;
    }
}
