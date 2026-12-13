using AppMAUIRobot;
using SkiaSharp;

static void Assert(bool condition, string message)
{
	if (!condition)
		throw new InvalidOperationException(message);
}

Assert(FaceRecognition.IsCompatibleShape([-1, 3, 112, 112], [1, 512]), "Lote de entrada dinâmico deve ser aceito.");
Assert(FaceRecognition.IsCompatibleShape([1, 3, 112, 112], [-1, 512]), "Lote de saída dinâmico deve ser aceito.");
Assert(!FaceRecognition.IsCompatibleShape([2, 3, 112, 112], [1, 512]), "Lote fixo de tamanho 2 deve ser rejeitado.");
Assert(!FaceRecognition.IsCompatibleShape([-1, 3, 224, 224], [1, 512]), "Tamanho de imagem inválido deve ser rejeitado.");
Assert(!FaceRecognition.IsCompatibleShape([-1, 3, 112, 112], [1, 256]), "Tamanho de embedding inválido deve ser rejeitado.");
Console.WriteLine("Validação de formatos aprovada.");

if (args.Length != 0)
{
	var modelPath = Path.GetFullPath(args[0]);
	var dataPath = Path.Combine(Path.GetDirectoryName(modelPath)!, "face-recognition-check-data");
	if (Directory.Exists(dataPath))
		throw new IOException($"O diretório de teste já existe: {dataPath}");
	var modelDirectory = Path.Combine(dataPath, "models");
	var testModel = Path.Combine(modelDirectory, "arcface-glintr100.onnx");
	try
	{
		Directory.CreateDirectory(modelDirectory);
		File.Copy(modelPath, testModel);
		Microsoft.Maui.Storage.FileSystem.AppDataDirectory = dataPath;
		var recognition = new FaceRecognition();
		await recognition.EnsureReadyAsync(Console.WriteLine, CancellationToken.None);
		using var bitmap = new SKBitmap(112, 112);
		for (var y = 0; y < bitmap.Height; y++)
			for (var x = 0; x < bitmap.Width; x++)
				bitmap.SetPixel(x, y, new SKColor((byte)(x * 2), (byte)(y * 2), (byte)((x + y) % 256)));
		using var image = SKImage.FromBitmap(bitmap);
		using var png = image.Encode(SKEncodedImageFormat.Png, 100);
		var bytes = png.ToArray();
		var face = new FaceDetection(
		[
			new(38.2946f, 51.6963f), new(73.5318f, 51.5014f),
			new(56.0252f, 71.7366f), new(41.5493f, 92.3655f),
			new(70.7299f, 92.2041f)
		]);
		recognition.Register("Teste", bytes, face);
		Assert(recognition.RegisteredPeopleCount == 1, "Cadastro não foi salvo.");
		var frame = new DetectionFrame(112, 112, [face]);
		Assert(recognition.Recognize(bytes, frame).Faces[0].Identity == "Teste", "A mesma imagem não foi reconhecida.");
		var reloaded = new FaceRecognition();
		await reloaded.EnsureReadyAsync(Console.WriteLine, CancellationToken.None);
		Assert(reloaded.RegisteredPeopleCount == 1, "Cadastro não foi carregado do disco.");
		Assert(reloaded.Recognize(bytes, frame).Faces[0].Identity == "Teste", "Cadastro recarregado não foi reconhecido.");
		Console.WriteLine("Inicialização, cadastro e reconhecimento com ArcFace aprovados.");
	}
	finally
	{
		var gallery = Path.Combine(dataPath, "face-gallery.json");
		if (File.Exists(gallery))
			File.Delete(gallery);
		if (File.Exists(testModel))
			File.Delete(testModel);
		if (Directory.Exists(modelDirectory))
			Directory.Delete(modelDirectory);
		if (Directory.Exists(dataPath))
			Directory.Delete(dataPath);
	}
}

namespace AppMAUIRobot
{
	internal sealed record FaceDetection(IReadOnlyList<SKPoint> Keypoints, string? Identity = null);
	internal sealed record DetectionFrame(int Width, int Height, IReadOnlyList<FaceDetection> Faces);
}

namespace Microsoft.Maui.Storage
{
	internal static class FileSystem
	{
		public static string AppDataDirectory { get; set; } = "";
	}
}
