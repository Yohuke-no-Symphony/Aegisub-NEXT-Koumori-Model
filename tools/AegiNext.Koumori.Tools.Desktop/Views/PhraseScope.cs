using System.Globalization;
using System.Runtime.InteropServices;
using AegiNext.Koumori.Tools.Core;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Input;
using Avalonia.Media;
using Avalonia.Media.Imaging;
using Avalonia.Platform;
using Avalonia.VisualTree;

namespace AegiNext.Koumori.Tools.Desktop.Views;

internal sealed class PhraseScope : Control
{
    public static readonly StyledProperty<PhraseCase?> SourceProperty = AvaloniaProperty.Register<PhraseScope, PhraseCase?>(nameof(Source));
    public static readonly StyledProperty<decimal?> StartProperty = AvaloniaProperty.Register<PhraseScope, decimal?>(nameof(Start));
    public static readonly StyledProperty<decimal?> EndProperty = AvaloniaProperty.Register<PhraseScope, decimal?>(nameof(End));
    public static readonly StyledProperty<decimal?> BoundaryProperty = AvaloniaProperty.Register<PhraseScope, decimal?>(nameof(Boundary));

    private static readonly IBrush Background = Brush.Parse("#0D1521");
    private static readonly IPen Wave = new Pen(Brush.Parse("#91B7D6"));
    private static readonly IPen Reference = new Pen(Brush.Parse("#B7C7DA"), 2);
    private static readonly IPen Model = new Pen(Brush.Parse("#C79FFB"), 2);
    private static readonly IPen Proposal = new Pen(Brush.Parse("#FFBD6C"), 2);
    private static readonly IPen Active = new Pen(Brush.Parse("#62E1C5"), 1.5);
    private static readonly IPen Break = new Pen(Brushes.White, 1, DashStyle.Dash);
    private CancellationTokenSource? loading;
    private PhraseSignal? signal;
    private WriteableBitmap? spectrum;
    private string? error;

    static PhraseScope()
    {
        AffectsRender<PhraseScope>(StartProperty, EndProperty, BoundaryProperty);
    }

    public PhraseCase? Source
    {
        get => GetValue(SourceProperty);
        set => SetValue(SourceProperty, value);
    }

    public decimal? Start
    {
        get => GetValue(StartProperty);
        set => SetValue(StartProperty, value);
    }

    public decimal? End
    {
        get => GetValue(EndProperty);
        set => SetValue(EndProperty, value);
    }

    public decimal? Boundary
    {
        get => GetValue(BoundaryProperty);
        set => SetValue(BoundaryProperty, value);
    }

    internal Task Loading { get; private set; } = Task.CompletedTask;
    internal PhraseInterval? Range => signal?.Range;

    protected override void OnAttachedToVisualTree(VisualTreeAttachmentEventArgs e)
    {
        base.OnAttachedToVisualTree(e);
        Reload();
    }

    protected override void OnDetachedFromVisualTree(VisualTreeAttachmentEventArgs e)
    {
        Clear();
        base.OnDetachedFromVisualTree(e);
    }

    protected override void OnPropertyChanged(AvaloniaPropertyChangedEventArgs change)
    {
        base.OnPropertyChanged(change);
        if (change.Property == SourceProperty || change.Property == BoundsProperty
            && (int)Math.Ceiling(change.GetOldValue<Rect>().Width) != (int)Math.Ceiling(change.GetNewValue<Rect>().Width))
        {
            Reload();
        }
    }

    private void Clear()
    {
        loading?.Cancel();
        loading = null;
        spectrum?.Dispose();
        spectrum = null;
        signal = null;
        error = null;
        InvalidateVisual();
    }

    private void Reload()
    {
        Clear();
        if (this.IsAttachedToVisualTree() && Source is { } source && Bounds.Width > 0)
        {
            loading = new();
            Loading = LoadAsync(source, (int)Math.Ceiling(Bounds.Width), loading);
        }
    }

    private async Task LoadAsync(PhraseCase source, int columns, CancellationTokenSource request)
    {
        var token = request.Token;
        try
        {
            await Task.Delay(60, token);
            var result = await Task.Run(() => PhraseSignal.Read(source, columns, token), token);
            token.ThrowIfCancellationRequested();
            spectrum = CreateBitmap(result);
            signal = result;
        }
        catch (OperationCanceledException) when (token.IsCancellationRequested)
        {
        }
        catch (Exception exception)
        {
            if (!token.IsCancellationRequested)
            {
                error = exception.Message;
            }
        }
        finally
        {
            if (request == loading)
            {
                loading = null;
                InvalidateVisual();
            }
            request.Dispose();
        }
    }

    private static WriteableBitmap CreateBitmap(PhraseSignal data)
    {
        var width = data.Peaks.Length;
        var bitmap = new WriteableBitmap(new(width, PhraseSignal.BANDS), new(96, 96), PixelFormat.Bgra8888, AlphaFormat.Opaque);
        try
        {
            using var buffer = bitmap.Lock();
            var row = new int[width];
            for (var y = 0; y < PhraseSignal.BANDS; y++)
            {
                for (var x = 0; x < width; x++)
                {
                    var value = data.Intensities[(x + 1) * PhraseSignal.BANDS - 1 - y];
                    var r = Math.Clamp(value * 2 - 68, 11, 255);
                    var g = Math.Clamp(value * 2 - 246, 21, 243);
                    var b = Math.Min(37 + value, 330 - value);
                    row[x] = unchecked((int)0xff000000) | r << 16 | g << 8 | b;
                }
                Marshal.Copy(row, 0, buffer.Address + y * buffer.RowBytes, width);
            }
            return bitmap;
        }
        catch
        {
            bitmap.Dispose();
            throw;
        }
    }

    protected override void OnPointerPressed(PointerPressedEventArgs e)
    {
        base.OnPointerPressed(e);
        if (Range is not { } range || Bounds.Width <= 0)
        {
            return;
        }
        var point = e.GetCurrentPoint(this);
        var time = Math.Clamp(decimal.Round(range.Start + (range.End - range.Start) *
            (decimal)(point.Position.X / Bounds.Width), 2), range.Start, range.End);
        if (point.Properties.IsLeftButtonPressed && time < End)
        {
            SetCurrentValue(StartProperty, time);
            e.Handled = true;
        }
        else if (point.Properties.IsRightButtonPressed && time > Start)
        {
            SetCurrentValue(EndProperty, time);
            e.Handled = true;
        }
    }

    public override void Render(DrawingContext context)
    {
        var width = Bounds.Width;
        var height = Bounds.Height;
        var rect = new Rect(Bounds.Size);
        using var clip = context.PushClip(rect);
        context.FillRectangle(Background, rect);
        if (Source is not { } item || signal is null || spectrum is null || height < 42)
        {
            if (error is not null)
            {
                context.DrawText(Label(error), new(8, height / 2 - 8));
            }
            return;
        }
        var range = signal.Range;
        var top = height - 18;
        var mid = (top - 14) * .22;
        var scale = mid / Math.Max(.01, Math.Max(signal.Peaks.Max(), -signal.Troughs.Min()));
        for (var i = 0; i < signal.Peaks.Length; i++)
        {
            var x = (i + .5) * width / signal.Peaks.Length;
            var center = 14 + mid;
            context.DrawLine(Wave, new(x, center - scale * signal.Peaks[i]), new(x, center - scale * signal.Troughs[i]));
        }
        context.DrawImage(spectrum, new(0, 14 + 2 * mid, width, top - 14 - 2 * mid));
        Span(item.Original(), Reference, 3);
        if (!item.Blind)
        {
            foreach (var predicted in item.Predicted)
            {
                Span(predicted, Model, 7);
            }
            if (item.Suggestion() is { } proposal)
            {
                Span(proposal, Proposal, 11);
            }
        }
        if (Boundary is { } boundary)
        {
            Mark(boundary, Break);
        }
        if (Start is { } start)
        {
            Mark(start, Active);
        }
        if (End is { } end)
        {
            Mark(end, Active);
        }
        context.DrawText(Label($"{range.Start:0.###} s"), new(5, top));
        var last = Label($"{range.End:0.###} s");
        context.DrawText(last, new(width - last.Width - 5, top));

        double X(decimal time) => (double)((time - range.Start) / (range.End - range.Start)) * width;
        void Mark(decimal time, IPen pen) => context.DrawLine(pen, new(X(time), 0), new(X(time), top));
        void Span(PhraseInterval span, IPen pen, double y) => context.DrawLine(pen, new(X(span.Start), y), new(X(span.End), y));
    }

    private static FormattedText Label(string text) => new(text, CultureInfo.InvariantCulture,
        FlowDirection.LeftToRight, Typeface.Default, 11, Brushes.LightGray);
}
