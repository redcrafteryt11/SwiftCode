using System.Text;
using System.Text.RegularExpressions;

namespace SwiftCode.Core;

public sealed partial class BpeTokenizer
{
    private const int ByteBase = 256;

    private static readonly string[] Specials = ["<|user|>", "<|plan|>", "<|code|>", "<|end|>"];

    [GeneratedRegex(@" ?[A-Za-z]+| ?[0-9]+| ?[^A-Za-z0-9\s]+|\s+")]
    private static partial Regex ChunkPattern();

    private readonly Dictionary<(int, int), int> _merges;
    private readonly byte[][] _tokenBytes;
    private readonly int _specialStart;
    private readonly Dictionary<string, long[]> _cache = new();

    public int VocabSize => _tokenBytes.Length;

    public long User => _specialStart + 0;
    public long Plan => _specialStart + 1;
    public long Code => _specialStart + 2;
    public long End => _specialStart + 3;

    private BpeTokenizer(IReadOnlyList<(int a, int b)> merges)
    {
        _merges = new Dictionary<(int, int), int>(merges.Count);
        _specialStart = ByteBase + merges.Count;
        _tokenBytes = new byte[_specialStart + Specials.Length][];
        for (var b = 0; b < ByteBase; b++)
            _tokenBytes[b] = [(byte)b];
        for (var i = 0; i < merges.Count; i++)
        {
            var (a, b) = merges[i];
            var id = ByteBase + i;
            _merges[(a, b)] = id;
            _tokenBytes[id] = [.. _tokenBytes[a], .. _tokenBytes[b]];
        }
        for (var i = 0; i < Specials.Length; i++)
            _tokenBytes[_specialStart + i] = Encoding.UTF8.GetBytes(Specials[i]);
    }

    public static BpeTokenizer Train(string text, int vocabSize)
    {
        var targetMerges = Math.Max(0, vocabSize - ByteBase);

        var frequencies = new Dictionary<string, int>();
        foreach (Match match in ChunkPattern().Matches(text))
            frequencies[match.Value] = frequencies.GetValueOrDefault(match.Value) + 1;

        var words = new List<int[]>(frequencies.Count);
        var counts = new List<long>(frequencies.Count);
        foreach (var (chunk, count) in frequencies)
        {
            var bytes = Encoding.UTF8.GetBytes(chunk);
            var symbols = new int[bytes.Length];
            for (var i = 0; i < bytes.Length; i++)
                symbols[i] = bytes[i];
            words.Add(symbols);
            counts.Add(count);
        }

        var pairCounts = new Dictionary<(int, int), long>();
        var pairWords = new Dictionary<(int, int), HashSet<int>>();
        for (var w = 0; w < words.Count; w++)
            AddWord(words[w], counts[w], w, pairCounts, pairWords);

        var merges = new List<(int, int)>(targetMerges);
        while (merges.Count < targetMerges)
        {
            var best = BestPair(pairCounts);
            if (best is null) break;
            var pair = best.Value;
            var newId = ByteBase + merges.Count;
            merges.Add(pair);

            foreach (var w in pairWords[pair].ToArray())
            {
                RemoveWord(words[w], counts[w], w, pairCounts, pairWords);
                words[w] = Merge(words[w], pair.Item1, pair.Item2, newId);
                AddWord(words[w], counts[w], w, pairCounts, pairWords);
            }
        }

        return new BpeTokenizer(merges);
    }

    public static BpeTokenizer Load(string path)
    {
        using var reader = new BinaryReader(File.OpenRead(path));
        var count = reader.ReadInt32();
        var merges = new (int, int)[count];
        for (var i = 0; i < count; i++)
            merges[i] = (reader.ReadInt32(), reader.ReadInt32());
        return new BpeTokenizer(merges);
    }

    public void Save(string path)
    {
        var merges = new (int a, int b)[_merges.Count];
        foreach (var ((a, b), id) in _merges)
            merges[id - ByteBase] = (a, b);

        using var writer = new BinaryWriter(File.Create(path));
        writer.Write(merges.Length);
        foreach (var (a, b) in merges)
        {
            writer.Write(a);
            writer.Write(b);
        }
    }

    public long[] Encode(string text)
    {
        var result = new List<long>();
        foreach (Match match in ChunkPattern().Matches(text))
            result.AddRange(EncodeChunk(match.Value));
        return result.ToArray();
    }

    public long[] EncodeSafe(string text) => Encode(text);

    public long[] EncodeExample(string prompt, string plan, string code)
    {
        var result = new List<long> { User };
        result.AddRange(Encode(prompt));
        result.Add(Plan);
        result.AddRange(Encode(plan));
        result.Add(Code);
        result.AddRange(Encode(code));
        result.Add(End);
        return result.ToArray();
    }

    public long[] EncodePrompt(string prompt)
    {
        var result = new List<long> { User };
        result.AddRange(Encode(prompt));
        result.Add(Plan);
        return result.ToArray();
    }

    public string Decode(IEnumerable<long> tokens)
    {
        var bytes = new List<byte>();
        foreach (var token in tokens)
            if (token >= 0 && token < _specialStart)
                bytes.AddRange(_tokenBytes[token]);
        return Encoding.UTF8.GetString(bytes.ToArray());
    }

    private long[] EncodeChunk(string chunk)
    {
        if (_cache.TryGetValue(chunk, out var cached))
            return cached;

        var bytes = Encoding.UTF8.GetBytes(chunk);
        var symbols = new List<int>(bytes.Length);
        foreach (var b in bytes)
            symbols.Add(b);

        while (symbols.Count >= 2)
        {
            var bestId = int.MaxValue;
            var bestA = 0;
            var bestB = 0;
            for (var i = 0; i < symbols.Count - 1; i++)
                if (_merges.TryGetValue((symbols[i], symbols[i + 1]), out var id) && id < bestId)
                    (bestId, bestA, bestB) = (id, symbols[i], symbols[i + 1]);
            if (bestId == int.MaxValue) break;

            var merged = new List<int>(symbols.Count);
            var j = 0;
            while (j < symbols.Count)
            {
                if (j < symbols.Count - 1 && symbols[j] == bestA && symbols[j + 1] == bestB)
                {
                    merged.Add(bestId);
                    j += 2;
                }
                else
                {
                    merged.Add(symbols[j]);
                    j++;
                }
            }

            symbols = merged;
        }

        var encoded = new long[symbols.Count];
        for (var i = 0; i < symbols.Count; i++)
            encoded[i] = symbols[i];
        _cache[chunk] = encoded;
        return encoded;
    }

    private static int[] Merge(int[] symbols, int a, int b, int newId)
    {
        var result = new List<int>(symbols.Length);
        var i = 0;
        while (i < symbols.Length)
        {
            if (i < symbols.Length - 1 && symbols[i] == a && symbols[i + 1] == b)
            {
                result.Add(newId);
                i += 2;
            }
            else
            {
                result.Add(symbols[i]);
                i++;
            }
        }

        return result.ToArray();
    }

    private static (int, int)? BestPair(Dictionary<(int, int), long> pairCounts)
    {
        (int, int)? best = null;
        var bestCount = 1L;
        foreach (var (pair, count) in pairCounts)
        {
            if (count <= bestCount) continue;
            bestCount = count;
            best = pair;
        }

        return best;
    }

    private static void AddWord(int[] symbols, long count, int wordIndex,
        Dictionary<(int, int), long> pairCounts, Dictionary<(int, int), HashSet<int>> pairWords)
    {
        for (var i = 0; i < symbols.Length - 1; i++)
        {
            var pair = (symbols[i], symbols[i + 1]);
            pairCounts[pair] = pairCounts.GetValueOrDefault(pair) + count;
            if (!pairWords.TryGetValue(pair, out var set))
                pairWords[pair] = set = new HashSet<int>();
            set.Add(wordIndex);
        }
    }

    private static void RemoveWord(int[] symbols, long count, int wordIndex,
        Dictionary<(int, int), long> pairCounts, Dictionary<(int, int), HashSet<int>> pairWords)
    {
        for (var i = 0; i < symbols.Length - 1; i++)
        {
            var pair = (symbols[i], symbols[i + 1]);
            if (!pairCounts.TryGetValue(pair, out var c)) continue;
            c -= count;
            if (c <= 0)
            {
                pairCounts.Remove(pair);
                pairWords.Remove(pair);
            }
            else
            {
                pairCounts[pair] = c;
                if (pairWords.TryGetValue(pair, out var set)) set.Remove(wordIndex);
            }
        }
    }
}
