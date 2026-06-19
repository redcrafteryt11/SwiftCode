using TorchSharp;
using TorchSharp.Modules;
using static TorchSharp.torch;

namespace SwiftCode.Core;

public sealed class FeedForward : nn.Module<Tensor, Tensor>
{
    private readonly Sequential _net;

    public FeedForward(GptConfig config) : base(nameof(FeedForward))
    {
        _net = nn.Sequential(
            nn.Linear(config.NEmbed, 4 * config.NEmbed),
            nn.ReLU(),
            nn.Linear(4 * config.NEmbed, config.NEmbed),
            nn.Dropout(config.Dropout));
        RegisterComponents();
    }

    public override Tensor forward(Tensor x) => _net.forward(x);
}