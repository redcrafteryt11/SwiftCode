using SwiftCode.Core;
using TorchSharp;
using static TorchSharp.torch;

var device = cuda.is_available() ? CUDA : CPU;
Console.WriteLine($"Device: {device.type}");

var path = Path.Combine(AppContext.BaseDirectory, "data.txt");
var modelPath = Path.Combine(AppContext.BaseDirectory, "model.dat");
var vocabPath = Path.Combine(AppContext.BaseDirectory, "vocab.txt");

if (!File.Exists(path))
{
    Console.WriteLine("data.txt fehlt.");
    return;
}

var text = File.ReadAllText(path);
var tokenizer = new CharTokenizer(text);
Console.WriteLine($"VocabSize: {tokenizer.VocabSize}");

var config = new GptConfig(tokenizer.VocabSize);
var model = new GptModel(config);
model.to(device);

var mode = args.Length > 0 ? args[0] : "train";

if (mode == "train")
{
    var data = tokenizer.Encode(text);
    var trainer = new GptTrainer(model, data, device, config.BlockSize);
    trainer.Train(5000);
    model.save(modelPath);
    File.WriteAllText(vocabPath, tokenizer.Serialize());
    Console.WriteLine($"Modell gespeichert: {modelPath}");
}
else
{
    model.load(modelPath);
    model.eval();
    using var start = zeros(1, 1, dtype: ScalarType.Int64).to(device);
    using var generated = model.Generate(start, 1000);
    var tokens = generated[0].data<long>().ToArray();
    Console.WriteLine(tokenizer.Decode(tokens));
}