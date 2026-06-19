using TorchSharp;
using TorchSharp.Modules;
using static TorchSharp.torch;

namespace SwiftCode.Core;

public sealed class BigramModel : nn.Module<Tensor, Tensor>
{
    private readonly Embedding _embedding;

    public BigramModel(int vocabSize) : base(nameof(BigramModel))
    {
        _embedding = nn.Embedding(vocabSize, vocabSize);
        RegisterComponents();
    }

    public override Tensor forward(Tensor idx)
    {
        return _embedding.forward(idx);
    }

    public Tensor Generate(Tensor idx, int maxNewTokens)
    {
        for (var i = 0; i < maxNewTokens; i++)
        {
            using var logits = forward(idx);
            using var last = logits[.., -1, ..];
            using var probs = nn.functional.softmax(last, -1);
            using var next = multinomial(probs, 1);
            idx = cat([idx, next], 1);
        }
        return idx;
    }
}