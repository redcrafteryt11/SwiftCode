using TorchSharp;
using TorchSharp.Modules;
using static TorchSharp.torch;

namespace SwiftCode.Core;

public sealed class GptModel : nn.Module<Tensor, Tensor>
{
    private readonly Embedding _tokenEmbedding;
    private readonly Embedding _positionEmbedding;
    private readonly Sequential _blocks;
    private readonly LayerNorm _lnFinal;
    private readonly Linear _head;
    private readonly int _blockSize;

    public GptModel(GptConfig config) : base(nameof(GptModel))
    {
        _blockSize = config.BlockSize;
        _tokenEmbedding = nn.Embedding(config.VocabSize, config.NEmbed);
        _positionEmbedding = nn.Embedding(config.BlockSize, config.NEmbed);
        var blocks = new List<nn.Module<Tensor, Tensor>>();
        for (var i = 0; i < config.NLayer; i++)
            blocks.Add(new Block(config));
        _blocks = nn.Sequential(blocks);
        _lnFinal = nn.LayerNorm(config.NEmbed);
        _head = nn.Linear(config.NEmbed, config.VocabSize);
        RegisterComponents();
    }

    public override Tensor forward(Tensor idx)
    {
        var t = idx.shape[1];
        using var tok = _tokenEmbedding.forward(idx);
        using var pos = _positionEmbedding.forward(arange(t, dtype: ScalarType.Int64, device: idx.device));
        using var x0 = tok + pos;
        using var x1 = _blocks.forward(x0);
        using var x2 = _lnFinal.forward(x1);
        return _head.forward(x2);
    }

    public Tensor Generate(Tensor idx, int maxNewTokens)
    {
        for (var i = 0; i < maxNewTokens; i++)
        {
            using var cond = idx.shape[1] <= _blockSize ? idx.alias() : idx[.., (int)(idx.shape[1] - _blockSize)..];
            using var logits = forward(cond);
            using var last = logits[.., -1, ..];
            using var probs = nn.functional.softmax(last, -1);
            using var next = multinomial(probs, 1);
            var newIdx = cat([idx, next], 1);
            idx.Dispose();
            idx = newIdx;
        }
        return idx;
    }
}