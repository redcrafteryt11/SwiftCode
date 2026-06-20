using SwiftCode.Core;
using TorchSharp;
using static TorchSharp.torch;

var device = cuda.is_available() ? CUDA : CPU;
var dataPath = Path.Combine(AppContext.BaseDirectory, "data.jsonl");
var modelPath = Path.Combine(AppContext.BaseDirectory, "model.dat");
var tokenizerPath = Path.Combine(AppContext.BaseDirectory, "tokenizer.bpe");

var mode = args.Length > 0 ? args[0] : "chat";

if (mode == "train")
{
    if (!File.Exists(dataPath))
    {
        Console.WriteLine("data.jsonl fehlt.");
        return;
    }

    var jsonOptions = new System.Text.Json.JsonSerializerOptions { PropertyNameCaseInsensitive = true };
    var examples = new List<Example>();
    foreach (var line in File.ReadLines(dataPath))
    {
        if (string.IsNullOrWhiteSpace(line)) continue;
        var ex = System.Text.Json.JsonSerializer.Deserialize<Example>(line, jsonOptions);
        if (ex is not null)
            examples.Add(ex);
    }

    if (examples.Count == 0)
    {
        Console.WriteLine("Keine gültigen Beispiele in data.jsonl.");
        return;
    }

    var allText = string.Join("\n", examples.SelectMany(e => new[] { e.Prompt ?? "", e.Plan ?? "", e.Code ?? "" }));
    var bpe = BpeTokenizer.Train(allText, 8000);
    bpe.Save(tokenizerPath);
    Console.WriteLine($"Device: {device.type} | VocabSize: {bpe.VocabSize} | Beispiele: {examples.Count}");
    var config = new GptConfig(bpe.VocabSize);
    var model = new GptModel(config);
    model.to(device);
    var data = new List<long>();
    foreach (var ex in examples)
        data.AddRange(bpe.EncodeExample(ex.Prompt ?? "", ex.Plan ?? "", ex.Code ?? ""));
    var trainer = new GptTrainer(model, data.ToArray(), device, config.BlockSize, modelPath, batchSize: 3, accumulationSteps: 16);
    trainer.Train(20000);
    Console.WriteLine($"Bestes Modell gespeichert: {modelPath}");
    return;
}

if (!File.Exists(modelPath) || !File.Exists(tokenizerPath))
{
    Console.WriteLine("Kein trainiertes Modell gefunden. Erst 'train' ausführen.");
    return;
}

var tokenizer = BpeTokenizer.Load(tokenizerPath);
var cfg = new GptConfig(tokenizer.VocabSize);
var gpt = new GptModel(cfg);
gpt.to(device);
gpt.load(modelPath);
gpt.eval();

var maxTokens = 500;
var temperature = 0.8;

Console.WriteLine();
Console.WriteLine("  SwiftCode");
Console.WriteLine("  Beschreibe, was ich bauen soll — ich plane und schreibe den Code.");
Console.WriteLine("  Befehle: /tokens <n>, /temp <wert>, /exit");
Console.WriteLine();

while (true)
{
    Console.Write("> ");
    var input = Console.ReadLine();
    if (input is null) break;
    input = input.Trim();
    if (input.Length == 0) continue;

    if (input == "/exit") break;
    if (input.StartsWith("/tokens "))
    {
        if (int.TryParse(input[8..], out var n) && n > 0) { maxTokens = n; Console.WriteLine($"  tokens = {n}"); }
        else Console.WriteLine("  Ungültige Zahl.");
        continue;
    }
    if (input.StartsWith("/temp "))
    {
        if (double.TryParse(input[6..], System.Globalization.CultureInfo.InvariantCulture, out var v) && v > 0) { temperature = v; Console.WriteLine($"  temp = {v}"); }
        else Console.WriteLine("  Ungültiger Wert.");
        continue;
    }

    var encoded = tokenizer.EncodePrompt(input);
    var promptLen = encoded.Length;

    using var context = tensor(encoded, dtype: ScalarType.Int64).reshape(1, encoded.Length).to(device);
    using var generated = gpt.Generate(context.alias(), maxTokens, temperature, stopToken: tokenizer.End);
    var tokens = generated[0].data<long>().ToArray();

    var codeIdx = Array.IndexOf(tokens, tokenizer.Code, promptLen);
    Console.WriteLine();
    if (codeIdx >= 0)
    {
        Console.WriteLine("Plan:");
        Console.WriteLine(tokenizer.Decode(tokens[promptLen..codeIdx]));
        Console.WriteLine();
        Console.WriteLine("Code:");
        Console.WriteLine(tokenizer.Decode(tokens[(codeIdx + 1)..]));
    }
    else
    {
        Console.WriteLine(tokenizer.Decode(tokens[promptLen..]));
    }
    Console.WriteLine();
}

record Example(string Prompt, string Plan, string Code);