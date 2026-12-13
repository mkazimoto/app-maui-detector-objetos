using CommunityToolkit.Maui.Core;
using CommunityToolkit.Maui.Views;
using Microsoft.Extensions.DependencyInjection;
using System.Diagnostics;

namespace AppMAUIRobot;

public partial class MainPage : ContentPage
{
	private CameraView? camera;
	private GraphicsView? detectionOverlay;
	private DetectionOverlayDrawable? overlayDrawable;
	private CancellationTokenSource? detectionCancellation;
	private readonly FaceRecognition faceRecognition = new();
	private readonly SemaphoreSlim recognitionActionLock = new(1, 1);
	private string? pendingEnrollmentName;
	private string? recognitionFailure;
	private volatile bool recognitionLoading;
	private volatile bool recognitionReady;
	private bool active;
	private int frameIntervalMilliseconds;

	public MainPage()
	{
		InitializeComponent();
		FrameIntervalSlider.ValueChanged += OnFrameIntervalChanged;
		FrameIntervalSlider.Value = 0;
		frameIntervalMilliseconds = 0;
		FrameIntervalLabel.Text = "Pausa entre quadros: 0 ms";
	}

	protected override async void OnAppearing()
	{
		base.OnAppearing();
		active = true;
		try
		{
			if (await Permissions.RequestAsync<Permissions.Camera>() != PermissionStatus.Granted)
			{
				StatusLabel.Text = "Permita o acesso à câmera nas configurações do dispositivo.";
				return;
			}

			var provider = IPlatformApplication.Current!.Services.GetRequiredService<ICameraProvider>();
			await provider.RefreshAvailableCameras(CancellationToken.None);
			if (!active)
				return;

			var front = provider.AvailableCameras?.FirstOrDefault(c => c.Position == CameraPosition.Front);
			if (front is null)
			{
				StatusLabel.Text = "Nenhuma câmera frontal foi encontrada.";
				return;
			}

			camera = new CameraView { SelectedCamera = front };
			var captureResolution = front.SupportedResolutions
				.OrderBy(resolution => Math.Abs(resolution.Width * resolution.Height - 640d * 480d))
				.FirstOrDefault();
			if (captureResolution.Width > 0 && captureResolution.Height > 0)
				camera.ImageCaptureResolution = captureResolution;
			camera.MediaCaptureFailed += (_, args) =>
				SetDetectionStatus($"Falha ao capturar imagem: {args.FailureReason}");

			CameraContainer.Children.Clear();
			CameraContainer.Children.Add(camera);
			overlayDrawable = new DetectionOverlayDrawable(front.Position == CameraPosition.Front);
			detectionOverlay = new GraphicsView
			{
				Drawable = overlayDrawable,
				InputTransparent = true
			};
			CameraContainer.Children.Add(detectionOverlay);
			StatusLabel.Text = "Iniciando detecção ao vivo...";
			detectionCancellation = new CancellationTokenSource();
			_ = RunDetectionLoopAsync(camera, overlayDrawable, detectionCancellation);
		}
		catch (Exception ex)
		{
			StatusLabel.Text = $"Não foi possível iniciar a câmera: {ex.Message}";
		}
	}

	protected override void OnDisappearing()
	{
		active = false;
		detectionCancellation?.Cancel();
		detectionCancellation = null;
		if (camera is not null)
		{
			camera.StopCameraPreview();
			CameraContainer.Children.Remove(camera);
			camera.Dispose();
			camera = null;
		}
		detectionOverlay = null;
		overlayDrawable = null;
		base.OnDisappearing();
	}

	private async Task RunDetectionLoopAsync(
		CameraView activeCamera,
		DetectionOverlayDrawable drawable,
		CancellationTokenSource cancellation)
	{
		var token = cancellation.Token;
		try
		{
			await WaitForHandlerAsync(activeCamera, token);
			await WaitForLoadedAsync(activeCamera, token);
			SetDetectionStatus("Conectando a câmera...");
			await activeCamera.StartCameraPreview(token);
			recognitionLoading = true;
			try
			{
				await faceRecognition.EnsureReadyAsync(SetDetectionStatus, token);
				recognitionReady = true;
				SetRecognitionStatus(
					$"Reconhecimento ativo · {faceRecognition.RegisteredPeopleCount} pessoa(s) cadastrada(s)");
			}
			catch (OperationCanceledException) when (token.IsCancellationRequested)
			{
				throw;
			}
			catch (Exception ex)
			{
				recognitionReady = false;
				recognitionFailure = $"Reconhecimento indisponível: {ex.Message}";
				SetRecognitionStatus(recognitionFailure);
			}
			finally
			{
				recognitionLoading = false;
			}

			while (active && !token.IsCancellationRequested)
			{
				var frameTimer = Stopwatch.StartNew();
				SetDetectionStatus("Capturando quadro...");
				using var captureTimeout = CancellationTokenSource.CreateLinkedTokenSource(token);
				captureTimeout.CancelAfter(TimeSpan.FromSeconds(10));
				Stream capture;
				try
				{
					capture = await activeCamera.CaptureImage(captureTimeout.Token);
				}
				catch (OperationCanceledException) when (!token.IsCancellationRequested)
				{
					SetDetectionStatus("Captura sem resposta; reiniciando a prévia...");
					activeCamera.StopCameraPreview();
					await Task.Delay(250, token);
					await activeCamera.StartCameraPreview(token);
					continue;
				}

				using (capture)
				{
					using var bytes = new MemoryStream();
					await capture.CopyToAsync(bytes, token);
					SetDetectionStatus("Detectando rostos...");
					var image = bytes.ToArray();
					var frame = await Task.Run(() => ObjectDetector.Detect(image), token);
					await recognitionActionLock.WaitAsync(token);
					try
					{
						var enrollmentName = Interlocked.Exchange(ref pendingEnrollmentName, null);
						if (enrollmentName is not null && recognitionReady)
						{
							if (frame.Faces.Count == 1)
							{
								try
								{
									SetRecognitionStatus($"Cadastrando {enrollmentName}...");
									await Task.Run(
										() => faceRecognition.Register(enrollmentName, image, frame.Faces[0]), token);
									SetRecognitionStatus(
										$"{enrollmentName} cadastrado · {faceRecognition.RegisteredPeopleCount} pessoa(s)");
								}
								catch (OperationCanceledException) when (token.IsCancellationRequested)
								{
									throw;
								}
								catch (Exception ex)
								{
									SetRecognitionStatus($"Falha ao cadastrar {enrollmentName}: {ex.Message}");
								}
							}
							else
							{
								Interlocked.CompareExchange(ref pendingEnrollmentName, enrollmentName, null);
								SetRecognitionStatus(frame.Faces.Count == 0
									? "Para cadastrar, mantenha um rosto visível."
									: "Para cadastrar, deixe apenas uma pessoa no enquadramento.");
							}
						}
					}
					finally
					{
						recognitionActionLock.Release();
					}

					if (recognitionReady)
					{
						try
						{
							frame = await Task.Run(() => faceRecognition.Recognize(image, frame), token);
						}
						catch (OperationCanceledException) when (token.IsCancellationRequested)
						{
							throw;
						}
						catch (Exception ex)
						{
							recognitionReady = false;
							recognitionFailure = $"Falha no reconhecimento: {ex.Message}";
							SetRecognitionStatus(recognitionFailure);
						}
					}

					if (!active || token.IsCancellationRequested)
						break;

					MainThread.BeginInvokeOnMainThread(() =>
					{
						if (!active || !ReferenceEquals(camera, activeCamera))
							return;

						frameTimer.Stop();
						drawable.SetFrame(frame);
						detectionOverlay?.Invalidate();
						StatusLabel.Text = $"{frame.Faces.Count} rosto(s) · {frameTimer.ElapsedMilliseconds} ms/quadro · ao vivo";
					});
				}

				var interval = Volatile.Read(ref frameIntervalMilliseconds);
				if (interval > 0)
					await Task.Delay(interval, token);
			}
		}
		catch (OperationCanceledException) when (token.IsCancellationRequested)
		{
		}
		catch (Exception ex)
		{
			MainThread.BeginInvokeOnMainThread(() =>
			{
				if (active)
					StatusLabel.Text = $"Falha na detecção ao vivo: {ex.Message}";
			});
		}
		finally
		{
			if (ReferenceEquals(detectionCancellation, cancellation))
				detectionCancellation = null;
			cancellation.Dispose();
		}
	}

	private void SetDetectionStatus(string message)
	{
		MainThread.BeginInvokeOnMainThread(() =>
		{
			if (active)
				StatusLabel.Text = message;
		});
	}

	private void SetRecognitionStatus(string message)
	{
		MainThread.BeginInvokeOnMainThread(() =>
		{
			if (active)
				RecognitionStatusLabel.Text = message;
		});
	}

	private void OnRegisterFaceClicked(object? sender, EventArgs e)
	{
		if (recognitionLoading)
		{
			SetRecognitionStatus("O modelo ainda está carregando; tente novamente em instantes.");
			return;
		}
		if (!recognitionReady)
		{
			SetRecognitionStatus(recognitionFailure ??
				"Reconhecimento ainda não está pronto. Aguarde a inicialização da câmera.");
			return;
		}

		var name = PersonNameEntry.Text?.Trim();
		if (string.IsNullOrWhiteSpace(name))
		{
			SetRecognitionStatus("Informe o nome antes de cadastrar.");
			return;
		}
		if (name.Length > 50)
		{
			SetRecognitionStatus("O nome deve ter até 50 caracteres.");
			return;
		}
		if (Interlocked.CompareExchange(ref pendingEnrollmentName, name, null) is not null)
		{
			SetRecognitionStatus("Já existe um cadastro aguardando um rosto.");
			return;
		}

		SetRecognitionStatus($"Aguardando um único rosto para cadastrar {name}...");
		PersonNameEntry.Unfocus();
	}

	private async void OnClearPeopleClicked(object? sender, EventArgs e)
	{
		if (!await DisplayAlertAsync(
			"Apagar cadastros",
			"Remover todos os rostos cadastrados neste dispositivo?",
			"Apagar",
			"Cancelar"))
			return;
		try
		{
			await recognitionActionLock.WaitAsync();
			try
			{
				Interlocked.Exchange(ref pendingEnrollmentName, null);
				await Task.Run(faceRecognition.Clear);
				SetRecognitionStatus("Cadastros removidos deste dispositivo.");
			}
			finally
			{
				recognitionActionLock.Release();
			}
		}
		catch (Exception ex)
		{
			SetRecognitionStatus($"Não foi possível apagar os cadastros: {ex.Message}");
		}
	}

	private void OnFrameIntervalChanged(object? sender, ValueChangedEventArgs e)
	{
		frameIntervalMilliseconds = (int)(Math.Round(e.NewValue / 100) * 100);
		FrameIntervalLabel.Text = $"Pausa entre quadros: {frameIntervalMilliseconds} ms";
	}

	private static async Task WaitForHandlerAsync(VisualElement element, CancellationToken token)
	{
		if (element.Handler is not null)
			return;

		var handlerReady = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
		EventHandler? handlerChanged = null;
		handlerChanged = (_, _) =>
		{
			if (element.Handler is not null)
				handlerReady.TrySetResult(true);
		};
		element.HandlerChanged += handlerChanged;
		try
		{
			if (element.Handler is not null)
				return;
			await handlerReady.Task.WaitAsync(token);
		}
		finally
		{
			element.HandlerChanged -= handlerChanged;
		}
	}

	private static async Task WaitForLoadedAsync(VisualElement element, CancellationToken token)
	{
		if (element.IsLoaded)
			return;

		var loaded = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
		EventHandler? onLoaded = null;
		onLoaded = (_, _) => loaded.TrySetResult(true);
		element.Loaded += onLoaded;
		try
		{
			if (element.IsLoaded)
				return;
			await loaded.Task.WaitAsync(token);
		}
		finally
		{
			element.Loaded -= onLoaded;
		}
	}
}
