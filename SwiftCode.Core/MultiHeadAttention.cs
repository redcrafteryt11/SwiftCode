using TorchSharp;
using TorchSharp.Modules;
using static TorchSharp.torch;

namespace SwiftCode.Core;

public sealed class MultiHeadAttention : nn.Module<Tensor, Tensor>
{
    private readonly Linear _qkv;
    private readonly Linear _proj;
    private readonly Dropout _dropout;
    private readonly int _nHead;

    public MultiHeadAttention(GptConfig config) : base(nameof(MultiHeadAttention))
    {
        _nHead = config.NHead;
        _qkv = nn.Linear(config.NEmbed, 3 * config.NEmbed, hasBias: false);
        _proj = nn.Linear(config.NEmbed, config.NEmbed);
        _dropout = nn.Dropout(config.Dropout);
        RegisterComponents();
    }

    public override Tensor forward(Tensor x)
    {
        var (b, t, c) = (x.shape[0], x.shape[1], x.shape[2]);
        var hd = c / _nHead;
        using var qkv = _qkv.forward(x);
        using var split = qkv.view(b, t, 3, _nHead, hd);
        using var perm = split.permute(2, 0, 3, 1, 4);
        using var qv = perm[0];
        using var kv = perm[1];
        using var vv = perm[2];
        using var q = qv.contiguous();
        using var k = kv.contiguous();
        using var v = vv.contiguous();
        using var att = nn.functional.scaled_dot_product_attention(q, k, v, is_casual: true);
        using var tr = att.transpose(1, 2);
        using var cont = tr.contiguous();
        using var merged = cont.view(b, t, c);
        using var projected = _proj.forward(merged);
        return _dropout.forward(projected);
    }
}
