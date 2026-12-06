#:project ../src/LittleLM.Core/LittleLM.Core.csproj

// Milestone 3 experiment: `dotnet run experiments/xor-mlp.cs`
//
// The smallest problem that needs a hidden layer. XOR cannot be solved by a line (a single linear
// layer): the two classes sit at opposite corners of a square. Two linear layers with a non-linearity
// between them can fold the space and solve it. Without the non-linearity the two layers collapse into
// one, and the best the network can do is guess ½ for everything.
//
// Run A: Linear(2→8) → ReLU → Linear(8→1)       Run B: the same with ReLU replaced by identity.

using LittleLM.Core;

var x = Tensor.FromRows([0f, 0f], [0f, 1f], [1f, 0f], [1f, 1f]);
var y = Tensor.FromRows([0f], [1f], [1f], [0f]);

const int steps = 1500;
const int every = 250;

var withRelu = new Mlp(2, 8, 1, new Random(7), Functions.Relu);
var without = new Mlp(2, 8, 1, new Random(7), static t => t * 1f);

var a = Train.Fit(withRelu, x, y, Losses.MeanSquaredError, new Sgd(withRelu.Parameters(), 0.1f), steps, every);
var b = Train.Fit(without, x, y, Losses.MeanSquaredError, new Sgd(without.Parameters(), 0.1f), steps, every);

Console.WriteLine($"{"step",6} {"loss (ReLU)",14} {"loss (identity)",16}   MSE; the identity model cannot go below 0.25");
for (var i = 0; i < steps; i += every)
{
    Console.WriteLine($"{i,6} {a[i],14:G5} {b[i],16:G5}");
}

Console.WriteLine();
Console.WriteLine("Predictions after training (0 and 1 are the targets):");
Console.WriteLine($"  {"input",8} {"target",7} {"ReLU",8} {"identity",9}");

var pa = withRelu.ForwardNoGrad(x);
var pb = without.ForwardNoGrad(x);
for (var i = 0; i < 4; i++)
{
    Console.WriteLine($"  {x[i, 0]} {x[i, 1]}      {y[i, 0],7:G3} {pa[i, 0],8:G4} {pb[i, 0],9:G4}");
}

// What the hidden neurons learned: each row is one input, each column one of the 8 hidden units after ReLU.
Console.WriteLine();
Console.WriteLine("Hidden activations (after ReLU) — the network's internal representation of the four inputs:");
var hidden = Functions.Relu(withRelu.Hidden.ForwardNoGrad(x));
for (var i = 0; i < 4; i++)
{
    Console.WriteLine($"  [{string.Join(", ", hidden.Data.Skip(i * 8).Take(8).Select(v => v.ToString("0.00")))}]");
}

Console.WriteLine();
Console.WriteLine("The identity model's best strategy is to output ½ everywhere: MSE = 0.25. It got there.");
Console.WriteLine("The ReLU model carved the square into regions — a representation no single line can produce.");
