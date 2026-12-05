namespace LittleLM.Core;

/// <summary>Formatting helpers for shapes and tensors, used by error messages, debugging and experiments.</summary>
public static class Format
{
    /// <summary>Renders a shape as <c>[2, 3]</c>.</summary>
    public static string Shape(ReadOnlySpan<int> shape)
    {
        var parts = new string[shape.Length];
        for (var i = 0; i < shape.Length; i++)
        {
            parts[i] = shape[i].ToString();
        }

        return "[" + string.Join(", ", parts) + "]";
    }

    /// <summary>
    /// Pretty-prints a tensor of any rank, e.g. <c>[[1, 2], [3, 4]]</c>.
    /// Long dimensions are abbreviated with an ellipsis after <paramref name="maxPerDim"/> items.
    /// </summary>
    public static string Tensor(Tensor t, int maxPerDim = 6)
    {
        var sb = new System.Text.StringBuilder();
        Append(sb, t, maxPerDim, new int[t.Rank], 0, 0);
        return sb.ToString();
    }

    private static void Append(System.Text.StringBuilder sb, Tensor t, int max, int[] index, int dim, int offset)
    {
        var size = t.Shape[dim];
        var isLast = dim == t.Rank - 1;
        var stride = t.Strides[dim];

        sb.Append('[');
        var shown = Math.Min(size, max);
        for (var i = 0; i < shown; i++)
        {
            if (i > 0)
            {
                sb.Append(", ");
            }

            index[dim] = i;
            if (isLast)
            {
                sb.Append(t.Data[offset + i].ToString("0.###"));
            }
            else
            {
                Append(sb, t, max, index, dim + 1, offset + i * stride);
            }
        }

        if (size > max)
        {
            sb.Append(", ...");
        }

        sb.Append(']');
    }
}
