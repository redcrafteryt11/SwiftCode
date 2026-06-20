using System.Diagnostics;
using TorchSharp;
using static TorchSharp.torch;

namespace SwiftCode.Core;

public sealed class GptTrainer
{
    private readonly GptModel _model;
    private readonly Tensor _train;
    private readonly Tensor _val;
    private readonly Device _device;
    private readonly int _batchSize;
    private readonly int _blockSize;
    private readonly int _accumulationSteps;
    private readonly string _logPath;
    private readonly string _checkpointPath;

    public GptTrainer(GptModel model, long[] data, Device device, int blockSize, string checkpointPath,
        int batchSize = 32, int accumulationSteps = 1, string? logPath = null)
    {
        _model = model;
        _device = device;
        _blockSize = blockSize;
        _batchSize = batchSize;
        _accumulationSteps = Math.Max(1, accumulationSteps);
        _checkpointPath = checkpointPath;
        _logPath = logPath ?? Path.Combine(AppContext.BaseDirectory, "train.log");
        var n = (int)(data.Length * 0.9);
        _train = tensor(data[..n], dtype: ScalarType.Int64).to(device);
        _val = tensor(data[n..], dtype: ScalarType.Int64).to(device);
        Log($"Train tokens: {n:N0} | Val tokens: {data.Length - n:N0} | MicroBatch: {batchSize} | Accum: {_accumulationSteps} | EffBatch: {batchSize * _accumulationSteps} | Block: {blockSize}");
    }

    public void Train(int steps, double learningRate = 6e-4, int warmupSteps = 150, double weightDecay = 0.1,
        double maxGradNorm = 1.0, double minLrRatio = 0.1, int evalEvery = 250, int patience = 10)
    {
        using var optimizer = optim.AdamW(_model.parameters(), lr: learningRate, weight_decay: weightDecay);
        var scheduler = optim.lr_scheduler.LambdaLR(optimizer, epoch => LrFactor(epoch, steps, warmupSteps, minLrRatio));
        var totalParams = _model.parameters().Sum(p => p.numel());

        Log($"Parameter: {totalParams:N0} | Steps: {steps:N0} | PeakLR: {learningRate} | Warmup: {warmupSteps} | WD: {weightDecay} | ClipNorm: {maxGradNorm}");
        Log($"Device: {_device.type} | VRAM: {Vram()}");
        Log("Training gestartet.");

        var sw = Stopwatch.StartNew();
        var bestVal = float.MaxValue;
        var lastEvalStep = 0;
        var lastEvalTime = 0.0;
        var evalsWithoutImprovement = 0;

        for (var step = 0; step < steps; step++)
        {
            _model.train();
            optimizer.zero_grad();
            var trainLoss = 0f;
            for (var micro = 0; micro < _accumulationSteps; micro++)
            {
                using var scope = NewDisposeScope();
                var (x, y) = GetBatch(_train);
                using var logits = _model.forward(x);
                var (b, t, c) = (logits.shape[0], logits.shape[1], logits.shape[2]);
                using var loss = nn.functional.cross_entropy(logits.view(b * t, c), y.view(b * t)) / _accumulationSteps;
                loss.backward();
                trainLoss += loss.item<float>() * _accumulationSteps;
            }

            nn.utils.clip_grad_norm_(_model.parameters(), maxGradNorm);
            optimizer.step();
            scheduler.step();
            trainLoss /= _accumulationSteps;

            if (step % evalEvery == 0 || step == steps - 1)
            {
                var valLoss = EstimateVal();
                var elapsed = sw.Elapsed.TotalSeconds;
                var optDone = step - lastEvalStep;
                var timeChunk = elapsed - lastEvalTime;
                var optPerSec = optDone > 0 && timeChunk > 0 ? optDone / timeChunk : 0;
                var itPerSec = optPerSec * _accumulationSteps;
                var tokPerSec = itPerSec * _batchSize * _blockSize;
                var remaining = optPerSec > 0 ? (steps - step) / optPerSec : 0;
                var lr = scheduler.get_last_lr().First();
                var improved = valLoss < bestVal;
                var marker = improved ? " *best*" : "";
                Log($"step {step,5}/{steps} | train {trainLoss:F4} | val {valLoss:F4}{marker} | lr {lr:E2} | {itPerSec:F1} it/s | {tokPerSec:N0} tok/s | VRAM {Vram()} | eta {FormatTime(remaining)}");
                if (improved)
                {
                    bestVal = valLoss;
                    evalsWithoutImprovement = 0;
                    _model.save(_checkpointPath);
                    Log($"Checkpoint gespeichert: {_checkpointPath}");
                }
                else if (++evalsWithoutImprovement >= patience)
                {
                    Log($"Early-Stopping: {patience} Evals ohne Verbesserung. Abbruch bei step {step}.");
                    lastEvalStep = step;
                    lastEvalTime = elapsed;
                    break;
                }
                lastEvalStep = step;
                lastEvalTime = elapsed;
            }
        }

        sw.Stop();
        Log($"Training beendet. Gesamtzeit: {FormatTime(sw.Elapsed.TotalSeconds)} | Beste val-Loss: {bestVal:F4} | Bestes Modell: {_checkpointPath}");
    }

    private static double LrFactor(int step, int totalSteps, int warmupSteps, double minLrRatio)
    {
        if (warmupSteps > 0 && step < warmupSteps)
            return (step + 1) / (double)warmupSteps;
        var span = totalSteps - warmupSteps;
        var progress = span > 0 ? Math.Clamp((step - warmupSteps) / (double)span, 0.0, 1.0) : 1.0;
        return minLrRatio + (1 - minLrRatio) * 0.5 * (1 + Math.Cos(Math.PI * progress));
    }

    private (Tensor x, Tensor y) GetBatch(Tensor source)
    {
        using var ix = randint(0, source.shape[0] - _blockSize, _batchSize, dtype: ScalarType.Int64);
        var xs = new Tensor[_batchSize];
        var ys = new Tensor[_batchSize];
        for (var i = 0; i < _batchSize; i++)
        {
            var start = (int)ix[i].item<long>();
            xs[i] = source[start..(start + _blockSize)];
            ys[i] = source[(start + 1)..(start + _blockSize + 1)];
        }

        var x = stack(xs);
        var y = stack(ys);
        foreach (var s in xs) s.Dispose();
        foreach (var s in ys) s.Dispose();
        return (x, y);
    }

    private float EstimateVal()
    {
        _model.eval();
        using var noGrad = no_grad();
        using var scope = NewDisposeScope();
        var (x, y) = GetBatch(_val);
        using var logits = _model.forward(x);
        var (b, t, c) = (logits.shape[0], logits.shape[1], logits.shape[2]);
        using var loss = nn.functional.cross_entropy(logits.view(b * t, c), y.view(b * t));
        return loss.item<float>();
    }

    private static string Vram()
    {
        try
        {
            var psi = new ProcessStartInfo("nvidia-smi", "--query-gpu=memory.used,memory.total --format=csv,noheader,nounits")
            {
                RedirectStandardOutput = true,
                UseShellExecute = false,
                CreateNoWindow = true
            };
            using var p = Process.Start(psi);
            if (p is null) return "n/a";
            var line = p.StandardOutput.ReadLine();
            p.WaitForExit(2000);
            var parts = line?.Split(',');
            return parts is { Length: >= 2 } ? $"{parts[0].Trim()}/{parts[1].Trim()} MB" : "n/a";
        }
        catch
        {
            return "n/a";
        }
    }

    private void Log(string message)
    {
        var line = $"[{DateTime.Now:HH:mm:ss}] {message}";
        Console.WriteLine(line);
        File.AppendAllText(_logPath, line + Environment.NewLine);
    }

    private static string FormatTime(double seconds)
    {
        var ts = TimeSpan.FromSeconds(seconds);
        if (ts.TotalHours >= 1)
            return $"{(int)ts.TotalHours}h{ts.Minutes:D2}m{ts.Seconds:D2}s";
        if (ts.TotalMinutes >= 1)
            return $"{ts.Minutes}m{ts.Seconds:D2}s";
        return $"{ts.Seconds}s";
    }
}
