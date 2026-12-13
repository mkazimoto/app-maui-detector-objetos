using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using SkiaSharp;

namespace AppMAUIRobot;

internal sealed record Detection(
    string Label,
    float Confidence,
    float Left,
    float Top,
    float Right,
    float Bottom);

internal sealed record DetectionFrame(int Width, int Height, IReadOnlyList<Detection> Detections);

internal static class ObjectDetector
{
    private static readonly string[] Labels =
    [
        "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
        "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
        "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
        "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
        "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
        "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
        "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
        "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
        "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
        "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
        "toothbrush"
    ];

    private const int InputSize = 640;
    private const float ConfidenceThreshold = 0.45f;
    private const float IouThreshold = 0.45f;

    private static readonly Lazy<InferenceSession> Session = new(() =>
    {
        using var asset = FileSystem.OpenAppPackageFileAsync("yolov8n-axera.onnx").GetAwaiter().GetResult();
        using var buffer = new MemoryStream();
        asset.CopyTo(buffer);
        return new InferenceSession(buffer.ToArray());
    });

    public static DetectionFrame Detect(byte[] image)
    {
        using var stream = new SKMemoryStream(image);
        using var codec = SKCodec.Create(stream) ?? throw new InvalidDataException("Imagem inválida.");
        using var bitmap = SKBitmap.Decode(codec) ?? throw new InvalidDataException("Não foi possível decodificar a imagem.");
        var origin = (int)codec.EncodedOrigin;
        var swapped = origin >= 5;
        var originalWidth = swapped ? bitmap.Height : bitmap.Width;
        var originalHeight = swapped ? bitmap.Width : bitmap.Height;
        var scale = Math.Min((double)InputSize / originalWidth, (double)InputSize / originalHeight);
        var width = Math.Max(1, (int)(originalWidth * scale));
        var height = Math.Max(1, (int)(originalHeight * scale));
        var rawWidth = swapped ? height : width;
        var rawHeight = swapped ? width : height;
        using var resized = bitmap.Resize(new SKImageInfo(rawWidth, rawHeight), SKSamplingOptions.Default)
            ?? throw new InvalidDataException("Não foi possível redimensionar a imagem.");

        var session = Session.Value;
        var inputShape = session.InputMetadata["images"].Dimensions;
        if (inputShape.Length != 4 || inputShape[1] != 3 ||
            inputShape[2] != InputSize || inputShape[3] != InputSize)
            throw new InvalidDataException("O formato da entrada do modelo YOLO é incompatível.");
        var pixels = new DenseTensor<float>([1, 3, InputSize, InputSize]);
        for (var y = 0; y < InputSize; y++)
            for (var x = 0; x < InputSize; x++)
            {
                pixels[0, 0, y, x] = 114f / 255f;
                pixels[0, 1, y, x] = 114f / 255f;
                pixels[0, 2, y, x] = 114f / 255f;
            }

        for (var y = 0; y < height; y++)
        {
            for (var x = 0; x < width; x++)
            {
                var (sx, sy) = origin switch
                {
                    2 => (rawWidth - 1 - x, y),
                    3 => (rawWidth - 1 - x, rawHeight - 1 - y),
                    4 => (x, rawHeight - 1 - y),
                    5 => (y, x),
                    6 => (y, rawHeight - 1 - x),
                    7 => (rawWidth - 1 - y, rawHeight - 1 - x),
                    8 => (rawWidth - 1 - y, x),
                    _ => (x, y)
                };
                var color = resized.GetPixel(sx, sy);
                pixels[0, 0, y, x] = color.Red / 255f;
                pixels[0, 1, y, x] = color.Green / 255f;
                pixels[0, 2, y, x] = color.Blue / 255f;
            }
        }

        using var results = session.Run(
            [NamedOnnxValue.CreateFromTensor("images", pixels)]);
        if (results.Count != 6)
            throw new InvalidDataException("O modelo YOLO retornou um número inesperado de saídas.");

        var candidates = new List<Box>();
        var thresholdLogit = MathF.Log(ConfidenceThreshold / (1 - ConfidenceThreshold));
        int[] strides = [8, 16, 32];
        for (var scaleIndex = 0; scaleIndex < strides.Length; scaleIndex++)
        {
            var boxOutput = results[scaleIndex * 2].AsTensor<float>();
            var classOutput = results[scaleIndex * 2 + 1].AsTensor<float>();
            var boxShape = boxOutput.Dimensions;
            var classShape = classOutput.Dimensions;
            if (boxShape.Length != 4 || classShape.Length != 4 ||
                boxShape[0] != 1 || classShape[0] != 1 ||
                boxShape[1] != classShape[1] || boxShape[2] != classShape[2] ||
                classShape[3] != Labels.Length || boxShape[3] % 4 != 0)
                throw new InvalidDataException("O formato de saída do modelo YOLO é incompatível.");

            var gridHeight = boxShape[1];
            var gridWidth = boxShape[2];
            var regMax = boxShape[3] / 4;
            var stride = strides[scaleIndex];
            for (var y = 0; y < gridHeight; y++)
            {
                for (var x = 0; x < gridWidth; x++)
                {
                    var bestScore = float.NegativeInfinity;
                    var bestClass = -1;
                    for (var c = 0; c < Labels.Length; c++)
                    {
                        var score = classOutput[0, y, x, c];
                        if (score > bestScore)
                        {
                            bestScore = score;
                            bestClass = c;
                        }
                    }

                    if (bestScore < thresholdLogit)
                        continue;

                    var left = DecodeDistance(boxOutput, y, x, 0, regMax);
                    var top = DecodeDistance(boxOutput, y, x, 1, regMax);
                    var right = DecodeDistance(boxOutput, y, x, 2, regMax);
                    var bottom = DecodeDistance(boxOutput, y, x, 3, regMax);
                    var centerX = x + 0.5f;
                    var centerY = y + 0.5f;
                    var confidence = 1f / (1f + MathF.Exp(-bestScore));
                    candidates.Add(new Box(
                        Math.Clamp((centerX - left) * stride / (float)scale, 0, originalWidth),
                        Math.Clamp((centerY - top) * stride / (float)scale, 0, originalHeight),
                        Math.Clamp((centerX + right) * stride / (float)scale, 0, originalWidth),
                        Math.Clamp((centerY + bottom) * stride / (float)scale, 0, originalHeight),
                        confidence,
                        bestClass));
                }
            }
        }

        var kept = new List<Box>();
        foreach (var candidate in candidates.OrderByDescending(box => box.Confidence))
        {
            if (kept.Count >= 30)
                break;
            if (kept.Any(existing => existing.ClassId == candidate.ClassId &&
                                     IntersectionOverUnion(existing, candidate) > IouThreshold))
                continue;
            kept.Add(candidate);
        }

        var detections = kept.Select(box => new Detection(
            Labels[box.ClassId],
            box.Confidence,
            box.Left,
            box.Top,
            box.Right,
            box.Bottom)).ToArray();
        return new DetectionFrame(originalWidth, originalHeight, detections);
    }

    private static float DecodeDistance(Tensor<float> boxes, int y, int x, int side, int bins)
    {
        var max = float.NegativeInfinity;
        for (var bin = 0; bin < bins; bin++)
            max = Math.Max(max, boxes[0, y, x, side * bins + bin]);

        double sum = 0;
        double weighted = 0;
        for (var bin = 0; bin < bins; bin++)
        {
            var weight = Math.Exp(boxes[0, y, x, side * bins + bin] - max);
            sum += weight;
            weighted += weight * bin;
        }
        return (float)(weighted / sum);
    }

    private static float IntersectionOverUnion(Box first, Box second)
    {
        var left = Math.Max(first.Left, second.Left);
        var top = Math.Max(first.Top, second.Top);
        var right = Math.Min(first.Right, second.Right);
        var bottom = Math.Min(first.Bottom, second.Bottom);
        var intersection = Math.Max(0, right - left) * Math.Max(0, bottom - top);
        var firstArea = Math.Max(0, first.Right - first.Left) * Math.Max(0, first.Bottom - first.Top);
        var secondArea = Math.Max(0, second.Right - second.Left) * Math.Max(0, second.Bottom - second.Top);
        return intersection / (firstArea + secondArea - intersection + 1e-6f);
    }

    private sealed record Box(float Left, float Top, float Right, float Bottom, float Confidence, int ClassId);
}
