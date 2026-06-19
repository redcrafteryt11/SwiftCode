using TorchSharp;
using static TorchSharp.torch;

namespace SwiftCode.Core;

public sealed class GptTrainer
{
    private readonly GptModel _model;
    private readonly Tensor _train;
    private readonly Tensor _val;
    private readonly Device _device;
    private readonly int _batchSize;
    private readonly int _blockSize;

    public GptTrainer(GptModel model, long[] data, Device device, int blockSize, int batchSize = 32)
    {
        _model = model;
        _device = device;
        _blockSize = blockSize;
        _batchSize = batchSize;
        var n = (int)(data.Length * 0.9);
        _train = tensor(data[..n], dtype: ScalarType.Int64).to(device);
        _val = tensor(data[n..], dtype: ScalarType.Int64).to(device);
    }

    private (Tensor x, Tensor y) GetBatch(Tensor source)
    {
        using var ix = randint(0, source.shape[0] - _blockSize, _batchSize, dtype: ScalarType.Int64);
        var xs = new Tensor[_batchSize];
        var ys = new Tensor[_batchSize];
        for (var i = 0; i < _batchSize; i++)
        {
            var start = (int)ix[i].item<long>();
            xs[i] = source[start..(start + _blockSize)];
            ys[i] = source[(start + 1)..(start + _blockSize + 1)];
        }
        var x = stack(xs);
        var y = stack(ys);
        foreach (var t in xs) t.Dispose();
        foreach (var t in ys) t.Dispose();
        return (x, y);
    }

    public void Train(int steps, double learningRate = 3e-4, int evalEvery = 250)
    {
        var optimizer = optim.AdamW(_model.parameters(), learningRate);
        for (var step = 0; step < steps; step++)
        {
            _model.train();
            var (x, y) = GetBatch(_train);
            using var logits = _model.forward(x);
            var (b, t, c) = (logits.shape[0], logits.shape[1], logits.shape[2]);
            using var loss = nn.functional.cross_entropy(logits.view(b * t, c), y.view(b * t));
            optimizer.zero_grad();
            loss.backward();
            optimizer.step();
            x.Dispose();
            y.Dispose();
            if (step % evalEvery == 0)
                Console.WriteLine($"step {step}: train {loss.item<float>():F4} | val {EstimateVal():F4}");
        }
    }

    private float EstimateVal()
    {
        _model.eval();
        using var noGrad = no_grad();
        var (x, y) = GetBatch(_val);
        using var logits = _model.forward(x);
        var (b, t, c) = (logits.shape[0], logits.shape[1], logits.shape[2]);
        using var loss = nn.functional.cross_entropy(logits.view(b * t, c), y.view(b * t));
        var result = loss.item<float>();
        x.Dispose();
        y.Dispose();
        return result;
    }
}