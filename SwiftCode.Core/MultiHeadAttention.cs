using TorchSharp;
using TorchSharp.Modules;
using static TorchSharp.torch;

namespace SwiftCode.Core;

public sealed class MultiHeadAttention : nn.Module<Tensor, Tensor>
{
    private readonly ModuleList<Head> _heads;
    private readonly Linear _proj;
    private readonly Dropout _dropout;

    public MultiHeadAttention(GptConfig config) : base(nameof(MultiHeadAttention))
    {
        var headSize = config.NEmbed / config.NHead;
        _heads = new ModuleList<Head>();
        for (var i = 0; i < config.NHead; i++)
            _heads.Add(new Head(config, headSize));
        _proj = nn.Linear(config.NEmbed, config.NEmbed);
        _dropout = nn.Dropout(config.Dropout);
        RegisterComponents();
    }

    public override Tensor forward(Tensor x)
    {
        var outputs = new Tensor[_heads.Count];
        for (var i = 0; i < _heads.Count; i++)
            outputs[i] = _heads[i].forward(x);
        using var cat = torch.cat(outputs, -1);
        foreach (var o in outputs) o.Dispose();
        return _dropout.forward(_proj.forward(cat));
    }
}