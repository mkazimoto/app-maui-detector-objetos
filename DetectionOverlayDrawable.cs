using Microsoft.Maui.Graphics;

namespace AppMAUIRobot;

internal sealed class DetectionOverlayDrawable : IDrawable
{
	private readonly bool mirrorHorizontally;
	private DetectionFrame? frame;

	public DetectionOverlayDrawable(bool mirrorHorizontally)
	{
		this.mirrorHorizontally = mirrorHorizontally;
	}

	public void SetFrame(DetectionFrame value) => frame = value;

	public void Draw(ICanvas canvas, RectF dirtyRect)
	{
		var current = frame;
		if (current is null || current.Width <= 0 || current.Height <= 0 ||
			dirtyRect.Width <= 0 || dirtyRect.Height <= 0)
			return;

		var scale = Math.Max(dirtyRect.Width / current.Width, dirtyRect.Height / current.Height);
		var imageWidth = current.Width * scale;
		var imageHeight = current.Height * scale;
		var offsetX = dirtyRect.X + (dirtyRect.Width - imageWidth) / 2;
		var offsetY = dirtyRect.Y + (dirtyRect.Height - imageHeight) / 2;
		canvas.StrokeColor = Colors.Lime;
		canvas.StrokeSize = 3;
		var font = Microsoft.Maui.Graphics.Font.DefaultBold;
		const float fontSize = 14;
		canvas.Font = font;
		canvas.FontSize = fontSize;

		foreach (var detection in current.Faces)
		{
			var left = offsetX + (mirrorHorizontally
				? current.Width - detection.Right
				: detection.Left) * scale;
			var top = offsetY + detection.Top * scale;
			var width = (detection.Right - detection.Left) * scale;
			var height = (detection.Bottom - detection.Top) * scale;
			if (width <= 0 || height <= 0)
				continue;

			canvas.StrokeColor = Colors.Lime;
			canvas.StrokeSize = 3;
			canvas.DrawRectangle(left, top, width, height);
			var label = $"{detection.Identity ?? detection.Label} {detection.Confidence:P0} · {detection.Direction}";
			var textSize = canvas.GetStringSize(label, font, fontSize);
			var labelWidth = Math.Min(dirtyRect.Width, textSize.Width + 10);
			var labelHeight = Math.Max(22, textSize.Height + 4);
			var labelTop = Math.Max(dirtyRect.Y, top - labelHeight);
			canvas.FillColor = Colors.Lime;
			canvas.FillRectangle(left, labelTop, labelWidth, labelHeight);
			canvas.FontColor = Colors.Black;
			canvas.DrawString(label, left + 5, labelTop + 2, HorizontalAlignment.Left);

			var centerX = left + width / 2;
			var centerY = top + height / 2;
			var directionX = mirrorHorizontally ? -detection.DirectionX : detection.DirectionX;
			if (directionX == 0 && detection.DirectionY == 0)
			{
				canvas.StrokeColor = Colors.DeepSkyBlue;
				canvas.StrokeSize = 3;
				canvas.DrawCircle(centerX, centerY, 8);
				canvas.FillColor = Colors.DeepSkyBlue;
				canvas.FillCircle(centerX, centerY, 3);
				continue;
			}
			var arrowLength = Math.Max(35f, Math.Min(width, height) * 0.55f);
			var endX = centerX + directionX * arrowLength;
			var endY = centerY + detection.DirectionY * arrowLength;
			canvas.StrokeColor = Colors.DeepSkyBlue;
			canvas.StrokeSize = 5;
			canvas.DrawLine(centerX, centerY, endX, endY);
			var angle = MathF.Atan2(endY - centerY, endX - centerX);
			const float headLength = 14;
			const float headAngle = 0.55f;
			canvas.DrawLine(endX, endY,
				endX - headLength * MathF.Cos(angle - headAngle),
				endY - headLength * MathF.Sin(angle - headAngle));
			canvas.DrawLine(endX, endY,
				endX - headLength * MathF.Cos(angle + headAngle),
				endY - headLength * MathF.Sin(angle + headAngle));
		}
	}
}
