using TorchSharp;
using static TorchSharp.torch;

namespace SwiftCode.Core;

public sealed class Trainer
{
    private readonly BigramModel _model;
    private readonly Tensor _data;
    private readonly Device _device;
    private readonly int _batchSize;
    private readonly int _blockSize;

    public Trainer(BigramModel model, long[] data, Device device, int batchSize = 32, int blockSize = 8)
    {
        _model = model;
        _device = device;
        _batchSize = batchSize;
        _blockSize = blockSize;
        _data = tensor(data, dtype: ScalarType.Int64).to(device);
    }

    private (Tensor x, Tensor y) GetBatch()
    {
        using var ix = randint(0, _data.shape[0] - _blockSize, _batchSize, dtype: ScalarType.Int64);
        var xs = new Tensor[_batchSize];
        var ys = new Tensor[_batchSize];
        for (var i = 0; i < _batchSize; i++)
        {
            var start = (int)ix[i].item<long>();
            xs[i] = _data[start..(start + _blockSize)];
            ys[i] = _data[(start + 1)..(start + _blockSize + 1)];
        }
        var x = stack(xs).to(_device);
        var y = stack(ys).to(_device);
        foreach (var t in xs) t.Dispose();
        foreach (var t in ys) t.Dispose();
        return (x, y);
    }

    public void Train(int steps, double learningRate = 1e-2)
    {
        var optimizer = optim.AdamW(_model.parameters(), learningRate);
        _model.train();
        for (var step = 0; step < steps; step++)
        {
            var (x, y) = GetBatch();
            using var logits = _model.forward(x);
            var (b, t, c) = (logits.shape[0], logits.shape[1], logits.shape[2]);
            using var loss = nn.functional.cross_entropy(logits.view(b * t, c), y.view(b * t));
            optimizer.zero_grad();
            loss.backward();
            optimizer.step();
            if (step % 100 == 0)
                Console.WriteLine($"step {step}: loss {loss.item<float>():F4}");
            x.Dispose();
            y.Dispose();
        }
    }
}