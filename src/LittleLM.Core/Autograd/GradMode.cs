namespace LittleLM.Core;

/// <summary>
/// Switches gradient recording on and off. Forward passes during inference should not build a graph.
/// </summary>
/// <remarks>
/// <code>
/// using (GradMode.NoGrad())
/// {
///     var logits = model.Forward(tokens);   // nothing is recorded; nothing can be backpropagated
/// }
/// </code>
/// The flag is ambient (<see cref="AsyncLocal{T}"/>), so it also applies inside awaited calls
/// made from the scope. Note that it stores <em>disabled</em> rather than <em>enabled</em>: an
/// <see cref="AsyncLocal{T}"/> only has its initialiser's value in the execution context that ran
/// the initialiser, so a default of "enabled" would read as <c>false</c> on any other thread.
/// </remarks>
public static class GradMode
{
    private static readonly AsyncLocal<bool> Disabled = new();

    /// <summary>True when operations record their backward rules (the default).</summary>
    public static bool IsEnabled => !Disabled.Value;

    /// <summary>Disables gradient recording until the returned scope is disposed.</summary>
    public static NoGradScope NoGrad()
    {
        var previous = Disabled.Value;
        Disabled.Value = true;
        return new NoGradScope(previous);
    }

    /// <summary>The scope returned by <see cref="NoGrad"/>; dispose to restore the previous state.</summary>
    public readonly struct NoGradScope(bool wasDisabled) : IDisposable
    {
        public void Dispose() => Disabled.Value = wasDisabled;
    }
}
