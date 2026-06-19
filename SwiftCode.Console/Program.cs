using SwiftCode.Core;
using TorchSharp;
using static TorchSharp.torch;

var device = cuda.is_available() ? CUDA : CPU;
var dataPath = Path.Combine(AppContext.BaseDirectory, "data.txt");
var modelPath = Path.Combine(AppContext.BaseDirectory, "model.dat");
var tokenizerPath = Path.Combine(AppContext.BaseDirectory, "tokenizer.bpe");

var mode = args.Length > 0 ? args[0] : "chat";

if (mode == "train")
{
    if (!File.Exists(dataPath))
    {
        Console.WriteLine("data.txt fehlt.");
        return;
    }

    var text = File.ReadAllText(dataPath);
    var bpe = BpeTokenizer.Train(text, 8000);
    bpe.Save(tokenizerPath);
    Console.WriteLine($"Device: {device.type} | VocabSize: {bpe.VocabSize}");
    var config = new GptConfig(bpe.VocabSize);
    var model = new GptModel(config);
    model.to(device);
    var data = bpe.Encode(text);
    var trainer = new GptTrainer(model, data, device, config.BlockSize, batchSize: 3, accumulationSteps: 16);
    trainer.Train(6000);
    model.save(modelPath);
    Console.WriteLine($"Modell gespeichert: {modelPath}");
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
Console.WriteLine("  Gib einen Code-Anfang ein, ich schreibe ihn weiter.");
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

    var encoded = tokenizer.EncodeSafe(input);
    if (encoded.Length == 0)
    {
        Console.WriteLine("  Keins der Zeichen ist im Vokabular.");
        continue;
    }

    using var context = tensor(encoded, dtype: ScalarType.Int64).reshape(1, encoded.Length).to(device);
    using var generated = gpt.Generate(context.alias(), maxTokens, temperature);
    var tokens = generated[0].data<long>().ToArray();
    Console.WriteLine();
    Console.WriteLine(tokenizer.Decode(tokens));
    Console.WriteLine();
}