namespace SwiftCode.Core;

public sealed class CharTokenizer
{
    private readonly Dictionary<char, int> _stoi;
    private readonly char[] _itos;

    public int VocabSize => _itos.Length;

    public CharTokenizer(string text)
    {
        var chars = text.Distinct().OrderBy(c => c).ToArray();
        _itos = chars;
        _stoi = new Dictionary<char, int>();
        for (var i = 0; i < chars.Length; i++)
            _stoi[chars[i]] = i;
    }

    public long[] Encode(string text)
    {
        var result = new long[text.Length];
        for (var i = 0; i < text.Length; i++)
            result[i] = _stoi[text[i]];
        return result;
    }

    public long[] EncodeSafe(string text)
    {
        var result = new List<long>(text.Length);
        foreach (var c in text)
            if (_stoi.TryGetValue(c, out var id))
                result.Add(id);
        return result.ToArray();
    }

    public string Decode(IEnumerable<long> tokens)
    {
        return new string(tokens.Select(t => _itos[t]).ToArray());
    }

    public string Serialize() => new string(_itos);

    public static CharTokenizer FromVocab(string vocab) => new(vocab);
}
