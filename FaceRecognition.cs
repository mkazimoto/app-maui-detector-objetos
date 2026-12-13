using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using SkiaSharp;
using System.Security.Cryptography;
using System.Text.Json;

namespace AppMAUIRobot;

internal sealed class FaceRecognition
{
	private const int FaceSize = 112;
	private const int EmbeddingSize = 512;
	private const float MinimumSimilarity = 0.45f;
	private const string ModelSha256 = "4ab1d6435d639628a6f3e5008dd4f929edf4c4124b1a7169e1048f9fef534cdf";
	private const string ModelUrl =
		"https://huggingface.co/HammadNaseer/arcface-glintr100-onnx/resolve/bf78cadc02ff9c44225c51a913924f88fae7446a/glintr100.onnx";
	private static readonly HttpClient HttpClient = new() { Timeout = TimeSpan.FromMinutes(15) };
	private static readonly SKPoint[] ReferencePoints =
	[
		new(38.2946f, 51.6963f),
		new(73.5318f, 51.5014f),
		new(56.0252f, 71.7366f),
		new(41.5493f, 92.3655f),
		new(70.7299f, 92.2041f)
	];
	private readonly SemaphoreSlim modelLock = new(1, 1);
	private readonly object galleryLock = new();
	private List<SavedPerson> people = [];
	private InferenceSession? session;
	private bool galleryLoaded;

	public int RegisteredPeopleCount
	{
		get
		{
			lock (galleryLock)
				return people.Count;
		}
	}

	public async Task EnsureReadyAsync(Action<string> reportStatus, CancellationToken cancellationToken)
	{
		await modelLock.WaitAsync(cancellationToken);
		try
		{
			LoadGallery();
			if (session is not null)
				return;

			var modelDirectory = Path.Combine(Microsoft.Maui.Storage.FileSystem.AppDataDirectory, "models");
			Directory.CreateDirectory(modelDirectory);
			var modelPath = Path.Combine(modelDirectory, "arcface-glintr100.onnx");
			if (File.Exists(modelPath) && !await HasValidHashAsync(modelPath, cancellationToken))
				File.Delete(modelPath);

			if (!File.Exists(modelPath))
				await DownloadModelAsync(modelPath, reportStatus, cancellationToken);

			var loadedSession = new InferenceSession(modelPath);
			var inputShape = loadedSession.InputMetadata.Values.Single().Dimensions;
			var outputShape = loadedSession.OutputMetadata.Values.Single().Dimensions;
			if (!IsCompatibleShape(inputShape, outputShape))
			{
				loadedSession.Dispose();
				throw new InvalidDataException(
					$"O formato do modelo ArcFace não é compatível: entrada [{string.Join(", ", inputShape)}], saída [{string.Join(", ", outputShape)}].");
			}

			session = loadedSession;
		}
		finally
		{
			modelLock.Release();
		}
	}

	internal static bool IsCompatibleShape(IReadOnlyList<int> input, IReadOnlyList<int> output) =>
		input.Count == 4 && (input[0] == 1 || input[0] == -1) &&
		input[1] == 3 && input[2] == FaceSize && input[3] == FaceSize &&
		output.Count == 2 && (output[0] == 1 || output[0] == -1) && output[1] == EmbeddingSize;

	public void Register(string name, byte[] image, FaceDetection face)
	{
		lock (galleryLock)
		{
			EnsureGalleryLoaded();
			var (bitmap, origin) = DecodeImage(image);
			float[] embedding;
			using (bitmap)
				embedding = CreateEmbedding(bitmap, origin, face);

			var updatedPeople = people.ToList();
			var existingIndex = updatedPeople.FindIndex(person =>
				string.Equals(person.Name, name, StringComparison.OrdinalIgnoreCase));
			var person = new SavedPerson(name, embedding);
			if (existingIndex >= 0)
				updatedPeople[existingIndex] = person;
			else
				updatedPeople.Add(person);
			SaveGallery(updatedPeople);
			people = updatedPeople;
		}
	}

	public void Clear()
	{
		lock (galleryLock)
		{
			var path = GalleryPath;
			if (File.Exists(path))
				File.Delete(path);
			people = [];
			galleryLoaded = true;
		}
	}

	public DetectionFrame Recognize(byte[] image, DetectionFrame frame)
	{
		lock (galleryLock)
		{
			EnsureGalleryLoaded();
			if (session is null)
				throw new InvalidOperationException("O modelo ArcFace ainda não foi carregado.");
			if (frame.Faces.Count == 0)
				return frame;
			if (people.Count == 0)
				return frame with
				{
					Faces = frame.Faces.Select(face => face with { Identity = "Desconhecido" }).ToArray()
				};

			var (bitmap, origin) = DecodeImage(image);
			using (bitmap)
			{
				var recognized = frame.Faces.Select(face =>
				{
					var embedding = CreateEmbedding(bitmap, origin, face);
					var bestMatch = people
						.Select(person => (person.Name, Similarity: CosineSimilarity(embedding, person.Embedding)))
						.OrderByDescending(match => match.Similarity)
						.FirstOrDefault();
					var identity = bestMatch.Name is not null && bestMatch.Similarity >= MinimumSimilarity
						? bestMatch.Name
						: "Desconhecido";
					return face with { Identity = identity };
				}).ToArray();
				return frame with { Faces = recognized };
			}
		}
	}

	private float[] CreateEmbedding(SKBitmap bitmap, int origin, FaceDetection face)
	{
		var activeSession = session
			?? throw new InvalidOperationException("O modelo ArcFace ainda não foi carregado.");
		var transform = FitAffineTransform(face.Keypoints, ReferencePoints);
		var input = new DenseTensor<float>([1, 3, FaceSize, FaceSize]);
		var determinant = transform.A * transform.E - transform.B * transform.D;
		if (Math.Abs(determinant) < 1e-8)
			throw new InvalidDataException("Não foi possível alinhar os pontos faciais.");

		for (var y = 0; y < FaceSize; y++)
		{
			for (var x = 0; x < FaceSize; x++)
			{
				var targetX = x - transform.C;
				var targetY = y - transform.F;
				var uprightX = (transform.E * targetX - transform.B * targetY) / determinant;
				var uprightY = (-transform.D * targetX + transform.A * targetY) / determinant;
				var rawPoint = ToRawPoint(origin, bitmap.Width, bitmap.Height, uprightX, uprightY);
				var color = rawPoint.X >= 0 && rawPoint.Y >= 0 &&
					rawPoint.X < bitmap.Width && rawPoint.Y < bitmap.Height
					? bitmap.GetPixel(
						Math.Clamp((int)Math.Round(rawPoint.X), 0, bitmap.Width - 1),
						Math.Clamp((int)Math.Round(rawPoint.Y), 0, bitmap.Height - 1))
					: SKColors.Black;

				input[0, 0, y, x] = color.Red / 255f;
				input[0, 1, y, x] = color.Green / 255f;
				input[0, 2, y, x] = color.Blue / 255f;
			}
		}

		var inputName = activeSession.InputMetadata.Keys.Single();
		using var results = activeSession.Run([NamedOnnxValue.CreateFromTensor(inputName, input)]);
		var output = results.Single(result => result.Name == activeSession.OutputMetadata.Keys.Single())
			.AsTensor<float>();
		var embedding = output.ToArray();
		if (embedding.Length != EmbeddingSize)
			throw new InvalidDataException($"O ArcFace retornou um embedding com {embedding.Length} valores; esperados {EmbeddingSize}.");

		var norm = MathF.Sqrt(embedding.Sum(value => value * value));
		if (!float.IsFinite(norm) || norm <= 1e-8f)
			throw new InvalidDataException("O ArcFace retornou um embedding inválido.");
		for (var i = 0; i < embedding.Length; i++)
			embedding[i] /= norm;
		return embedding;
	}

	private static float CosineSimilarity(IReadOnlyList<float> first, IReadOnlyList<float> second)
	{
		if (first.Count != EmbeddingSize || second.Count != EmbeddingSize)
			throw new InvalidDataException("Um cadastro facial tem dimensões inválidas.");
		var similarity = 0f;
		for (var i = 0; i < EmbeddingSize; i++)
			similarity += first[i] * second[i];
		return similarity;
	}

	private static (SKBitmap Bitmap, int Origin) DecodeImage(byte[] image)
	{
		using var stream = new SKMemoryStream(image);
		using var codec = SKCodec.Create(stream) ?? throw new InvalidDataException("Imagem inválida.");
		var bitmap = SKBitmap.Decode(codec)
			?? throw new InvalidDataException("Não foi possível decodificar a imagem.");
		return (bitmap, (int)codec.EncodedOrigin);
	}

	private static SKPoint ToRawPoint(int origin, int rawWidth, int rawHeight, double x, double y) =>
		origin switch
		{
			2 => new SKPoint((float)(rawWidth - 1 - x), (float)y),
			3 => new SKPoint((float)(rawWidth - 1 - x), (float)(rawHeight - 1 - y)),
			4 => new SKPoint((float)x, (float)(rawHeight - 1 - y)),
			5 => new SKPoint((float)y, (float)x),
			6 => new SKPoint((float)y, (float)(rawHeight - 1 - x)),
			7 => new SKPoint((float)(rawWidth - 1 - y), (float)(rawHeight - 1 - x)),
			8 => new SKPoint((float)(rawWidth - 1 - y), (float)x),
			_ => new SKPoint((float)x, (float)y)
		};

	private static AffineTransform FitAffineTransform(
		IReadOnlyList<SKPoint> source,
		IReadOnlyList<SKPoint> target)
	{
		if (source.Count != 5 || target.Count != 5)
			throw new InvalidDataException("O alinhamento facial exige cinco pontos.");

		var normal = new double[3, 3];
		var rightX = new double[3];
		var rightY = new double[3];
		for (var i = 0; i < source.Count; i++)
		{
			var x = (double)source[i].X;
			var y = (double)source[i].Y;
			var values = new[] { x, y, 1d };
			for (var row = 0; row < 3; row++)
			{
				rightX[row] += values[row] * target[i].X;
				rightY[row] += values[row] * target[i].Y;
				for (var column = 0; column < 3; column++)
					normal[row, column] += values[row] * values[column];
			}
		}

		var xTransform = Solve3By3(normal, rightX);
		var yTransform = Solve3By3(normal, rightY);
		return new AffineTransform(
			xTransform[0], xTransform[1], xTransform[2],
			yTransform[0], yTransform[1], yTransform[2]);
	}

	private static double[] Solve3By3(double[,] matrix, double[] vector)
	{
		var augmented = new double[3, 4];
		for (var row = 0; row < 3; row++)
		{
			for (var column = 0; column < 3; column++)
				augmented[row, column] = matrix[row, column];
			augmented[row, 3] = vector[row];
		}

		for (var column = 0; column < 3; column++)
		{
			var pivot = column;
			for (var row = column + 1; row < 3; row++)
				if (Math.Abs(augmented[row, column]) > Math.Abs(augmented[pivot, column]))
					pivot = row;
			if (Math.Abs(augmented[pivot, column]) < 1e-10)
				throw new InvalidDataException("Os pontos faciais não permitem alinhamento.");
			for (var index = column; index < 4; index++)
				(augmented[column, index], augmented[pivot, index]) =
					(augmented[pivot, index], augmented[column, index]);
			var divisor = augmented[column, column];
			for (var index = column; index < 4; index++)
				augmented[column, index] /= divisor;
			for (var row = 0; row < 3; row++)
			{
				if (row == column)
					continue;
				var factor = augmented[row, column];
				for (var index = column; index < 4; index++)
					augmented[row, index] -= factor * augmented[column, index];
			}
		}

		return [augmented[0, 3], augmented[1, 3], augmented[2, 3]];
	}

	private async Task DownloadModelAsync(
		string modelPath,
		Action<string> reportStatus,
		CancellationToken cancellationToken)
	{
		var temporaryPath = $"{modelPath}.{Guid.NewGuid():N}.tmp";
		try
		{
			reportStatus("Baixando o modelo ArcFace (aprox. 261 MB)...");
			using var response = await HttpClient.GetAsync(
				ModelUrl, HttpCompletionOption.ResponseHeadersRead, cancellationToken);
			response.EnsureSuccessStatusCode();
			await using var source = await response.Content.ReadAsStreamAsync(cancellationToken);
			await using (var destination = new FileStream(
				temporaryPath, FileMode.CreateNew, FileAccess.Write, FileShare.None, 81920, true))
			{
				var buffer = new byte[81920];
				long received = 0;
				int count;
				while ((count = await source.ReadAsync(buffer, cancellationToken)) > 0)
				{
					await destination.WriteAsync(buffer.AsMemory(0, count), cancellationToken);
					received += count;
					if (received % (8 * 1024 * 1024) < count)
						reportStatus($"Baixando ArcFace: {received / (1024 * 1024)} MB recebidos...");
				}
			}

			if (!await HasValidHashAsync(temporaryPath, cancellationToken))
				throw new InvalidDataException("O arquivo ArcFace baixado não passou na validação SHA-256.");
			File.Move(temporaryPath, modelPath, true);
		}
		finally
		{
			if (File.Exists(temporaryPath))
				File.Delete(temporaryPath);
		}
	}

	private static async Task<bool> HasValidHashAsync(string path, CancellationToken cancellationToken)
	{
		await using var file = File.OpenRead(path);
		using var sha256 = SHA256.Create();
		var hash = await sha256.ComputeHashAsync(file, cancellationToken);
		return Convert.ToHexString(hash).Equals(ModelSha256, StringComparison.OrdinalIgnoreCase);
	}

	private void EnsureGalleryLoaded()
	{
		lock (galleryLock)
		{
			if (galleryLoaded)
				return;
			LoadGallery();
		}
	}

	private void LoadGallery()
	{
		lock (galleryLock)
		{
			if (galleryLoaded)
				return;
			var path = GalleryPath;
			if (File.Exists(path))
				people = JsonSerializer.Deserialize<List<SavedPerson>>(File.ReadAllText(path))
					?? throw new InvalidDataException("O arquivo de cadastros faciais está vazio ou inválido.");
			galleryLoaded = true;
		}
	}

	private static void SaveGallery(IReadOnlyList<SavedPerson> gallery)
	{
		var path = GalleryPath;
		Directory.CreateDirectory(Path.GetDirectoryName(path)!);
		var temporaryPath = $"{path}.{Guid.NewGuid():N}.tmp";
		try
		{
			File.WriteAllText(temporaryPath, JsonSerializer.Serialize(gallery));
			File.Move(temporaryPath, path, true);
		}
		finally
		{
			if (File.Exists(temporaryPath))
				File.Delete(temporaryPath);
		}
	}

	private static string GalleryPath =>
		Path.Combine(Microsoft.Maui.Storage.FileSystem.AppDataDirectory, "face-gallery.json");

	private sealed record SavedPerson(string Name, float[] Embedding);
	private readonly record struct AffineTransform(double A, double B, double C, double D, double E, double F);
}
