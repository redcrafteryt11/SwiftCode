using SwiftCode.Core;
using TorchSharp;
using static TorchSharp.torch;

var device = cuda.is_available() ? CUDA : CPU;
Console.WriteLine($"Device: {device.type}");

var path = "data.txt";
if (!File.Exists(path))
{
    Console.WriteLine("data.txt fehlt.");
    return;
}

var text = File.ReadAllText(path);
var tokenizer = new CharTokenizer(text);
Console.WriteLine($"VocabSize: {tokenizer.VocabSize}");

var data = tokenizer.Encode(text);
var model = new BigramModel(tokenizer.VocabSize);
model.to(device);

var trainer = new Trainer(model, data, device);
trainer.Train(3000);

model.eval();
using var start = zeros(1, 1, dtype: ScalarType.Int64).to(device);
using var generated = model.Generate(start, 500);
var tokens = generated[0].data<long>().ToArray();
Console.WriteLine(tokenizer.Decode(tokens));