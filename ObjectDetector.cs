using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using SkiaSharp;

namespace AppMAUIRobot;

internal sealed record FaceDetection(
	string Label,
	float Confidence,
	float Left,
	float Top,
	float Right,
	float Bottom,
	float DirectionX,
	float DirectionY,
	string Direction,
	IReadOnlyList<SKPoint> Keypoints,
	string? Identity = null);

internal sealed record DetectionFrame(int Width, int Height, IReadOnlyList<FaceDetection> Faces);

internal static class ObjectDetector
{
	private const int InputSize = 640;
	private const float ConfidenceThreshold = 0.55f;
	private const float IouThreshold = 0.4f;
	private static readonly int[] Strides = [8, 16, 32];

	private static readonly Lazy<InferenceSession> Session = new(() =>
	{
		using var asset = FileSystem.OpenAppPackageFileAsync("scrfd.onnx").GetAwaiter().GetResult();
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
		var inputName = session.InputMetadata.Keys.First();
		var inputShape = session.InputMetadata[inputName].Dimensions;
		if (inputShape.Length != 4 || inputShape[1] != 3 ||
			inputShape[2] != InputSize || inputShape[3] != InputSize)
			throw new InvalidDataException("O formato da entrada do modelo facial é incompatível.");

		var pixels = new DenseTensor<float>([1, 3, InputSize, InputSize]);
		for (var y = 0; y < InputSize; y++)
			for (var x = 0; x < InputSize; x++)
			{
				pixels[0, 0, y, x] = -0.99609375f;
				pixels[0, 1, y, x] = -0.99609375f;
				pixels[0, 2, y, x] = -0.99609375f;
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
				pixels[0, 0, y, x] = (color.Red - 127.5f) / 128f;
				pixels[0, 1, y, x] = (color.Green - 127.5f) / 128f;
				pixels[0, 2, y, x] = (color.Blue - 127.5f) / 128f;
			}
		}

		using var results = session.Run([NamedOnnxValue.CreateFromTensor(inputName, pixels)]);
		var candidates = new List<FaceCandidate>();
		foreach (var stride in Strides)
		{
			var gridSize = InputSize / stride;
			var expected = gridSize * gridSize * 2;
			var score = FindOutput(results, expected, 1);
			var box = FindOutput(results, expected, 4);
			var keypoints = FindOutput(results, expected, 10);
			for (var index = 0; index < expected; index++)
			{
				var confidence = Math.Clamp(Read(score, index, 0), 0f, 1f);
				if (confidence < ConfidenceThreshold)
					continue;

				var cellIndex = index / 2;
				var cellX = cellIndex % gridSize;
				var cellY = cellIndex / gridSize;
				var centerX = (cellX + 0.5f) * stride;
				var centerY = (cellY + 0.5f) * stride;
				var left = centerX - Read(box, index, 0) * stride;
				var top = centerY - Read(box, index, 1) * stride;
				var right = centerX + Read(box, index, 2) * stride;
				var bottom = centerY + Read(box, index, 3) * stride;
				var points = new SKPoint[5];
				for (var point = 0; point < points.Length; point++)
				{
					points[point] = new SKPoint(
						centerX + Read(keypoints, index, point * 2) * stride,
						centerY + Read(keypoints, index, point * 2 + 1) * stride);
				}

				candidates.Add(new FaceCandidate(
					Math.Clamp(left / (float)scale, 0, originalWidth),
					Math.Clamp(top / (float)scale, 0, originalHeight),
					Math.Clamp(right / (float)scale, 0, originalWidth),
					Math.Clamp(bottom / (float)scale, 0, originalHeight),
					confidence,
					points.Select(point => new SKPoint(
						point.X / (float)scale,
						point.Y / (float)scale)).ToArray()));
			}
		}

		var kept = new List<FaceCandidate>();
		foreach (var candidate in candidates.OrderByDescending(face => face.Confidence))
		{
			if (kept.Count >= 10)
				break;
			if (kept.Any(existing => IntersectionOverUnion(existing, candidate) > IouThreshold))
				continue;
			kept.Add(candidate);
		}

		var faces = kept.Select(CreateDetection).ToArray();
		return new DetectionFrame(originalWidth, originalHeight, faces);
	}

	private static FaceDetection CreateDetection(FaceCandidate face)
	{
		var eyeCenter = Midpoint(face.Keypoints[0], face.Keypoints[1]);
		var mouthCenter = Midpoint(face.Keypoints[3], face.Keypoints[4]);
		var faceCenter = new SKPoint((face.Left + face.Right) / 2, (face.Top + face.Bottom) / 2);
		var faceWidth = Math.Max(1f, face.Right - face.Left);
		var faceHeight = Math.Max(1f, face.Bottom - face.Top);
		var directionX = Math.Clamp((face.Keypoints[2].X - eyeCenter.X) / (faceWidth * 0.2f), -1f, 1f);
		var directionY = Math.Clamp(((eyeCenter.Y + mouthCenter.Y) / 2 - faceCenter.Y) / (faceHeight * 0.25f), -1f, 1f);
		if (Math.Abs(directionX) <= 0.25f)
			directionX = 0;
		if (Math.Abs(directionY) <= 0.25f)
			directionY = 0;

		var direction = directionX switch
		{
			< 0 when directionY < 0 => "cima/esquerda",
			< 0 when directionY > 0 => "baixo/esquerda",
			< 0 => "esquerda",
			> 0 when directionY < 0 => "cima/direita",
			> 0 when directionY > 0 => "baixo/direita",
			> 0 => "direita",
			_ when directionY < 0 => "cima",
			_ when directionY > 0 => "baixo",
			_ => "frente"
		};

		return new FaceDetection(
			"rosto",
			face.Confidence,
			face.Left,
			face.Top,
			face.Right,
			face.Bottom,
			directionX,
			directionY,
			direction,
			face.Keypoints);
	}

	private static Tensor<float> FindOutput(IDisposableReadOnlyCollection<DisposableNamedOnnxValue> results, int count, int width)
	{
		foreach (var result in results)
		{
			var tensor = result.AsTensor<float>();
			var dimensions = tensor.Dimensions;
			if (dimensions.Length == 3 && dimensions[1] == count && dimensions[2] == width)
				return tensor;
			if (dimensions.Length == 2 && dimensions[0] == count && dimensions[1] == width)
				return tensor;
		}
		throw new InvalidDataException($"O modelo facial não retornou a saída esperada ({count}x{width}).");
	}

	private static float Read(Tensor<float> tensor, int index, int component) =>
		tensor.Rank == 3 ? tensor[0, index, component] : tensor[index, component];

	private static SKPoint Midpoint(SKPoint first, SKPoint second) =>
		new((first.X + second.X) / 2, (first.Y + second.Y) / 2);

	private static float IntersectionOverUnion(FaceCandidate first, FaceCandidate second)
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

	private sealed record FaceCandidate(
		float Left,
		float Top,
		float Right,
		float Bottom,
		float Confidence,
		IReadOnlyList<SKPoint> Keypoints);
}
