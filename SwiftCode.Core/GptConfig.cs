namespace SwiftCode.Core;

public sealed record GptConfig(
    int VocabSize,
    int BlockSize = 128,
    int NEmbed = 256,
    int NHead = 8,
    int NLayer = 6,
    double Dropout = 0.1);