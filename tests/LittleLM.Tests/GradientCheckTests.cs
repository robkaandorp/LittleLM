using LittleLM.Core;

namespace LittleLM.Tests;

/// <summary>
/// Every differentiable operation, checked against a numerical gradient. If an operation is
/// missing from this file, its derivative is unverified.
/// </summary>
public sealed class GradientCheckTests
{
    private static Tensor[] Pair(int seedA, int seedB, params int[] shape) =>
    [
        GradientCheck.Random(shape, seedA),
        GradientCheck.Random(shape, seedB, 0.8f),
    ];

    // ------------------------------------------------------------ elementwise

    [Fact] public void Add() => GradientCheck.Check(a => a[0] + a[1], Pair(1, 2, 3, 4));

    [Fact] public void Sub() => GradientCheck.Check(a => a[0] - a[1], Pair(1, 2, 3, 4));

    [Fact] public void Mul() => GradientCheck.Check(a => a[0] * a[1], Pair(1, 2, 3, 4));

    [Fact] public void Div() => GradientCheck.Check(a => a[0] / (a[1] + 1.5f), Pair(1, 2, 3, 4));

    [Fact] public void Neg() => GradientCheck.Check(a => -a[0], [GradientCheck.Random([5], 3)]);

    [Fact] public void AddScalar() => GradientCheck.Check(a => a[0] + 0.25f, [GradientCheck.Random([5], 3)]);

    [Fact] public void MulScalar() => GradientCheck.Check(a => a[0] * -0.5f, [GradientCheck.Random([5], 3)]);

    [Fact] public void Exp() => GradientCheck.Check(a => Functions.Exp(a[0]), [GradientCheck.Random([4, 3], 3)]);

    [Fact] public void Log() => GradientCheck.Check(a => Functions.Log(a[0] + 2f), [GradientCheck.Random([4, 3], 3)]);

    [Fact] public void Relu() => GradientCheck.Check(a => Functions.Relu(a[0] + 0.3f), [GradientCheck.Random([6], 3)]);   // kept away from the kink at 0

    [Fact] public void Tanh() => GradientCheck.Check(a => Functions.Tanh(a[0]), [GradientCheck.Random([6], 3)]);

    [Fact] public void Sigmoid() => GradientCheck.Check(a => Functions.Sigmoid(a[0]), [GradientCheck.Random([6], 3)]);

    [Fact] public void Gelu() => GradientCheck.Check(a => Functions.Gelu(a[0]), [GradientCheck.Random([6], 3)]);

    // ------------------------------------------------------------ reductions

    [Fact] public void SumAll() => GradientCheck.Check(a => a[0].Sum(), [GradientCheck.Random([3, 4], 3)]);

    [Fact] public void SumAxisZero() => GradientCheck.Check(a => a[0].Sum(0), [GradientCheck.Random([3, 4], 3)]);

    [Fact] public void SumAxisOneKeepDims() => GradientCheck.Check(a => a[0].Sum(1, keepDims: true), [GradientCheck.Random([3, 4], 3)]);

    [Fact] public void SumAxisOneOfRankThree() => GradientCheck.Check(a => a[0].Sum(1), [GradientCheck.Random([2, 3, 4], 3)]);

    [Fact] public void MeanAxis() => GradientCheck.Check(a => a[0].Mean(1), [GradientCheck.Random([3, 4], 3)]);

    [Fact] public void MeanAll() => GradientCheck.Check(a => a[0].Mean(), [GradientCheck.Random([3, 4], 3)]);

    // ------------------------------------------------------------ linear algebra

    [Fact] public void MatMul2D() => GradientCheck.Check(
        a => TensorMath.MatMul(a[0], a[1]),
        GradientCheck.Random([3, 4], 1), GradientCheck.Random([4, 2], 2));

    [Fact] public void MatMulMatrixTimesVector() => GradientCheck.Check(
        a => TensorMath.MatMul(a[0], a[1]),
        GradientCheck.Random([3, 4], 1), GradientCheck.Random([4], 2));

    [Fact] public void MatMulVectorTimesMatrix() => GradientCheck.Check(
        a => TensorMath.MatMul(a[0], a[1]),
        GradientCheck.Random([4], 1), GradientCheck.Random([2, 4, 3], 2));

    [Fact] public void MatMulBatched() => GradientCheck.Check(
        a => TensorMath.MatMul(a[0], a[1]),
        GradientCheck.Random([2, 3, 4], 1), GradientCheck.Random([2, 4, 3], 2));

    [Fact] public void MatMulBatchTimesSharedMatrix() => GradientCheck.Check(
        a => TensorMath.MatMul(a[0], a[1]),
        GradientCheck.Random([2, 3, 4], 1), GradientCheck.Random([4, 3], 2));

    [Fact] public void MatMulSharedMatrixTimesBatch() => GradientCheck.Check(
        a => TensorMath.MatMul(a[0], a[1]),
        GradientCheck.Random([3, 4], 1), GradientCheck.Random([2, 4, 2], 2));

    [Fact] public void MatMulBatchTimesVector() => GradientCheck.Check(
        a => TensorMath.MatMul(a[0], a[1]),
        GradientCheck.Random([2, 3, 4], 1), GradientCheck.Random([4], 2));

    [Fact] public void Transpose() => GradientCheck.Check(a => TensorMath.Transpose(a[0]), [GradientCheck.Random([3, 4], 1)]);

    [Fact] public void AddToRows() => GradientCheck.Check(
        a => TensorMath.AddToRows(a[0], a[1]),
        GradientCheck.Random([3, 4], 1), GradientCheck.Random([4], 2));

    [Fact] public void AddToRowsRankThree() => GradientCheck.Check(
        a => TensorMath.AddToRows(a[0], a[1]),
        GradientCheck.Random([2, 3, 4], 1), GradientCheck.Random([4], 2));

    [Fact] public void Dot() => GradientCheck.Check(
        a => TensorMath.Dot(a[0], a[1]),
        GradientCheck.Random([5], 1), GradientCheck.Random([5], 2));

    // ------------------------------------------------------------ composite functions

    [Fact] public void Softmax() => GradientCheck.Check(a => TensorMath.Softmax(a[0]), [GradientCheck.Random([3, 5], 1, 2f)]);

    [Fact] public void SoftmaxRankThree() => GradientCheck.Check(a => TensorMath.Softmax(a[0]), [GradientCheck.Random([2, 3, 5], 1, 2f)]);

    [Fact] public void LayerNorm() => GradientCheck.Check(
        a => Functions.LayerNorm(a[0], a[1], a[2]),
        GradientCheck.Random([3, 6], 1), GradientCheck.Random([6], 2, 0.5f) + 1f, GradientCheck.Random([6], 3, 0.5f));

    [Fact] public void LayerNormRankThree() => GradientCheck.Check(
        a => Functions.LayerNorm(a[0], a[1], a[2]),
        GradientCheck.Random([2, 3, 5], 1), GradientCheck.Random([5], 2, 0.5f) + 1f, GradientCheck.Random([5], 3, 0.5f));

    [Fact] public void CrossEntropy() => GradientCheck.Check(
        a => Functions.CrossEntropyLoss(a[0], [2, 0, 3, 1]),
        GradientCheck.Random([4, 5], 1, 2f));

    // ------------------------------------------------------------ compositions: the chain rule at work

    [Fact] public void LinearLayerThenRelu() => GradientCheck.Check(
        a => Functions.Relu(TensorMath.AddToRows(TensorMath.MatMul(a[0], a[1]), a[2]) + 0.1f),
        GradientCheck.Random([4, 3], 1), GradientCheck.Random([3, 5], 2), GradientCheck.Random([5], 3));

    [Fact] public void TwoLayerMlp() => GradientCheck.Check(
        a =>
        {
            var h = Functions.Relu(TensorMath.MatMul(a[0], a[1]));
            return TensorMath.MatMul(h, a[2]);
        },
        GradientCheck.Random([3, 4], 1), GradientCheck.Random([4, 6], 2), GradientCheck.Random([6, 2], 3));

    [Fact] public void AttentionShapedComposition() => GradientCheck.Check(
        a =>
        {
            // scores = q·kᵀ / √d → softmax → ·v   (single head, batch of 2)
            var q = TensorMath.MatMul(a[0], a[1]);
            var k = TensorMath.MatMul(a[0], a[2]);
            var v = TensorMath.MatMul(a[0], a[3]);
            var scores = TensorMath.MatMul(q, TensorMath.Transpose(k)) * 0.35f;
            return TensorMath.MatMul(TensorMath.Softmax(scores), v);
        },
        GradientCheck.Random([3, 4], 1), GradientCheck.Random([4, 3], 2),
        GradientCheck.Random([4, 3], 3), GradientCheck.Random([4, 2], 4));

    [Fact] public void LossThroughLayerNormAndGelu() => GradientCheck.Check(
        a => Functions.Gelu(Functions.LayerNorm(TensorMath.MatMul(a[0], a[1]), a[2], a[3])),
        GradientCheck.Random([2, 3, 4], 1), GradientCheck.Random([4, 4], 2),
        GradientCheck.Random([4], 3, 0.5f) + 1f, GradientCheck.Random([4], 4, 0.5f));

    [Fact] public void SameTensorUsedTwice() => GradientCheck.Check(a => a[0] * a[0], [GradientCheck.Random([4], 1)]);
}
