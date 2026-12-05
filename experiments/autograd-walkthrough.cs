#:project ../src/LittleLM.Core/LittleLM.Core.csproj

// Milestone 2 experiment: `dotnet run experiments/autograd-walkthrough.cs`
//
// Reverse-mode automatic differentiation: every operation remembers its inputs and how to pass a
// gradient back to them. Backward() walks that graph in reverse order, applying the chain rule.
//
//   1. a small graph, printed with every gradient;
//   2. the same gradient computed numerically, to show they agree;
//   3. gradient descent: adjust the weights, little by little, until the output matches a target.

using LittleLM.Core;

// ---- 1. A graph: y = relu(x·W + b), L = mean(y) -----------------------------------------------

var x = Tensor.Of(1f, 2f).RequireGrad();                                   // input (tracked so we can see its gradient)
var w = Tensor.FromRows([1f, -2f], [3f, -3f]).RequireGrad();              // weights
var b = Tensor.Of(0.5f, 0.5f).RequireGrad();                              // biases

var h = TensorMath.AddToRows(TensorMath.MatMul(x, w), b);                 // x·W + b  = [7.5, −7.5]
var y = Functions.Relu(h);                                                // relu     = [7.5, 0]
var loss = y.Mean();                                                      // mean     = 3.75

Console.WriteLine("Forward:");
Console.WriteLine($"  x·W + b = {h}");
Console.WriteLine($"  relu    = {y}");
Console.WriteLine($"  loss    = {loss}");
Console.WriteLine();

// Backward() walks the graph: loss → relu → bias-add → matmul → leaves (x, w, b).
// Where relu clipped a value to 0, the gradient is 0 too — no learning signal flows through it.
loss.Backward();

Console.WriteLine("Backward (gradients of the loss with respect to every tensor):");
Console.WriteLine($"  ∂L/∂y    = {y.Grad}");
Console.WriteLine($"  ∂L/∂(xW+b) = {h.Grad}        <- second component is 0: relu cut it off");
Console.WriteLine($"  ∂L/∂b    = {b.Grad}");
Console.WriteLine($"  ∂L/∂W    = {w.Grad}");
Console.WriteLine($"  ∂L/∂x    = {x.Grad}");
Console.WriteLine();

// ---- 2. The same numbers, the slow way -----------------------------------------------------------

// Numerically: nudge one element of W, see how the loss moves. (L(w+h) − L(w−h)) / 2h.
const float step = 1e-3f;
var before = w[0, 0];
w[0, 0] = before + step;
var plus = Functions.Relu(TensorMath.AddToRows(TensorMath.MatMul(x, w), b)).Mean()[0];
w[0, 0] = before - step;
var minus = Functions.Relu(TensorMath.AddToRows(TensorMath.MatMul(x, w), b)).Mean()[0];
w[0, 0] = before;
var numerical = (plus - minus) / (2f * step);

Console.WriteLine($"∂L/∂W[0,0]:  autograd {w.Grad![0, 0]}, numerical {numerical:G6}");
Console.WriteLine();

// ---- 3. Gradient descent: learn a line ------------------------------------------------------------

// Fit y = w·x + b to the points (1, 3), (2, 5), (3, 7) — the answer is w = 2, b = 1.
// Each step: forward, loss, backward, nudge every parameter against its gradient, repeat.
// The prediction is written exactly as a linear layer writes it, x·W + b, with W a 1×1 matrix and
// b a 1-element bias — LittleLM does not broadcast [3] * [1], and it should not: x·W + b is the
// shape every layer of the model will have. M3 turns this into a `Linear` class.
var xs = Tensor.Of(1f, 2f, 3f).Reshape(3, 1);                             // one feature per point
var target = Tensor.Of(3f, 5f, 7f).Reshape(3, 1);
var w2 = Tensor.Of(0.5f).Reshape(1, 1).RequireGrad();
var b2 = Tensor.Of(0f).RequireGrad();
const float lr = 0.1f;

Console.WriteLine("Learning y = w·x + b from three points (target: w = 2, b = 1):");
Console.WriteLine($"  {"step",4} {"loss",10} {"w",8} {"b",8}");

for (var i = 0; i <= 200; i++)
{
    w2.ZeroGrad();
    b2.ZeroGrad();

    var prediction = TensorMath.AddToRows(TensorMath.MatMul(xs, w2), b2);   // [3, 1] · [1, 1] + [1] → [3, 1]
    var error = prediction - target;
    var mse = (error * error).Mean();
    mse.Backward();

    if (i % 40 == 0)
    {
        Console.WriteLine($"  {i,4} {mse[0],10:G5} {w2[0, 0],8:G5} {b2[0],8:G5}");
    }

    // The update itself is not part of the graph: edit the raw data, against the gradient.
    w2.Data[0] -= lr * w2.Grad![0, 0];
    b2.Data[0] -= lr * b2.Grad![0];
}

Console.WriteLine();
Console.WriteLine($"Learned: w = {w2[0, 0]:G5}, b = {b2[0]:G5}");
Console.WriteLine("This loop — forward, loss, backward, update — is exactly what milestone M3 wraps in an optimiser.");
