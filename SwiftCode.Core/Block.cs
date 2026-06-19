using TorchSharp;
using TorchSharp.Modules;
using static TorchSharp.torch;

namespace SwiftCode.Core;

public sealed class Block : nn.Module<Tensor, Tensor>
{
    private readonly MultiHeadAttention _attention;
    private readonly FeedForward _feedForward;
    private readonly LayerNorm _ln1;
    private readonly LayerNorm _ln2;

    public Block(GptConfig config) : base(nameof(Block))
    {
        _attention = new MultiHeadAttention(config);
        _feedForward = new FeedForward(config);
        _ln1 = nn.LayerNorm(config.NEmbed);
        _ln2 = nn.LayerNorm(config.NEmbed);
        RegisterComponents();
    }

    public override Tensor forward(Tensor x)
    {
        x = x + _attention.forward(_ln1.forward(x));
        x = x + _feedForward.forward(_ln2.forward(x));
        return x;
    }
}

