namespace SwiftCode.Core;

public sealed record GptConfig(
    int VocabSize,
    int BlockSize = 512,
    int NEmbed = 768,
    int NHead = 12,
    int NLayer = 12,
    double Dropout = 0.2);