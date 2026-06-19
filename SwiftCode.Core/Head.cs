using TorchSharp;
using TorchSharp.Modules;
using static TorchSharp.torch;

namespace SwiftCode.Core;

public sealed class Head : nn.Module<Tensor, Tensor>
{
    private readonly Linear _key;
    private readonly Linear _query;
    private readonly Linear _value;
    private readonly Dropout _dropout;
    private readonly Tensor _tril;
    private readonly int _headSize;

    public Head(GptConfig config, int headSize) : base(nameof(Head))
    {
        _headSize = headSize;
        _key = nn.Linear(config.NEmbed, headSize, hasBias: false);
        _query = nn.Linear(config.NEmbed, headSize, hasBias: false);
        _value = nn.Linear(config.NEmbed, headSize, hasBias: false);
        _dropout = nn.Dropout(config.Dropout);
        _tril = tril(ones(config.BlockSize, config.BlockSize));
        register_buffer("tril", _tril);
        RegisterComponents();
    }

    public override Tensor forward(Tensor x)
    {
        var t = x.shape[1];
        using var k = _key.forward(x);
        using var q = _query.forward(x);
        var v = _value.forward(x);
        using var scores = matmul(q, k.transpose(-2, -1)) * Math.Pow(_headSize, -0.5);
        using var mask = _tril[..(int)t, ..(int)t];
        using var masked = scores.masked_fill(mask.eq(0), double.NegativeInfinity);
        using var weights = _dropout.forward(nn.functional.softmax(masked, -1));
        return matmul(weights, v);
    }
}