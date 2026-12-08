namespace LittleLM.Core;

/// <summary>
/// The two forms of the GELU non-linearity used by GPT implementations. They are close but not equal
/// (a few thousandths at most), so a model trained with one should be evaluated with the same one.
/// </summary>
public enum GeluKind
{
    /// <summary>GPT-2's <c>0.5·x·(1 + tanh(√(2/π)·(x + 0.044715x³)))</c> approximation. LittleLM's default.</summary>
    TanhApproximate = 0,

    /// <summary><c>0.5·x·(1 + erf(x/√2))</c>, the default of <c>torch.nn.GELU</c> and therefore nanoGPT.</summary>
    ExactErf = 1,
}
