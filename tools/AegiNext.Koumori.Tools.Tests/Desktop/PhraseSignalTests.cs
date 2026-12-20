using AegiNext.Koumori.Tools.Core;
using AegiNext.Koumori.Tools.Desktop.Views;
using Avalonia.Controls;
using Avalonia.Headless;
using Avalonia.Headless.XUnit;

namespace AegiNext.Koumori.Tools.Tests.Desktop;

public sealed class PhraseSignalTests : IDisposable
{
    private readonly DirectoryInfo root = Directory.CreateTempSubdirectory("koumori signal ");

    [AvaloniaFact]
    public async Task ScopeRendersTheLatestSelectionAndDiscardsItsPreviewOnDetach()
    {
        var source = Voice(true);
        var scope = new PhraseScope { Source = source, Start = 2m, End = 3m, Boundary = 2.5m };
        var window = new Window { Width = 444, Height = 146, Content = scope };
        try
        {
            window.Show();
            scope.Source = source with { Start = 1.75m, SuggestedEnd = 3.25m, Predicted = [new(1.7m, 3m)] };
            await scope.Loading.WaitAsync(TestContext.Current.CancellationToken);
            Assert.Equal(new PhraseInterval(.75m, 4.25m), scope.Range);
            using var frame = window.CaptureRenderedFrame();
            Assert.NotNull(frame);
            scope.Source = source with { Blind = true, Split = "validation" };
            Assert.Null(scope.Range);
            await scope.Loading.WaitAsync(TestContext.Current.CancellationToken);
            Assert.Equal(new PhraseInterval(1, 4), scope.Range);
        }
        finally
        {
            window.Close();
        }
        Assert.Null(scope.Range);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ReadsOnlyTheContextWindowAndPreservesVoicedFrequencyAndTime(bool floatingPoint)
    {
        var row = Voice(floatingPoint);
        var signal = PhraseSignal.Read(row, 300, TestContext.Current.CancellationToken);
        Assert.Equal(new PhraseInterval(1, 4), signal.Range);
        Assert.Equal(300, signal.Peaks.Length);
        Assert.Equal(0, signal.Peaks[25]);
        Assert.InRange(signal.Peaks[150], .49f, .51f);
        Assert.InRange(signal.Troughs[150], -.51f, -.49f);
        var band = Enumerable.Range(0, PhraseSignal.BANDS).MaxBy(i => signal.Intensities[150 * PhraseSignal.BANDS + i]);
        Assert.InRange(band, 7, 8);
        Assert.Equal(0, signal.Intensities[25 * PhraseSignal.BANDS + band]);
        Assert.True(signal.Intensities[150 * PhraseSignal.BANDS + band] > 170);
        var extended = PhraseSignal.Read(row with { SuggestedStart = 1.8m, SuggestedEnd = 3.2m }, 325,
            TestContext.Current.CancellationToken);
        Assert.Equal(new PhraseInterval(.8m, 4.2m), extended.Range);
    }

    [Fact]
    public void RejectsTruncatedOrCancelledWaves()
    {
        var row = Voice(true);
        Assert.Throws<OperationCanceledException>(() => PhraseSignal.Read(row, 150, new(true)));
        using (var stream = File.OpenWrite(row.AudioPath))
        {
            stream.SetLength(128);
        }
        Assert.Throws<InvalidDataException>(() => PhraseSignal.Read(row, 150, TestContext.Current.CancellationToken));
    }

    private PhraseCase Voice(bool floatingPoint)
    {
        var path = Path.Combine(root.FullName, "audio.wav");
        using var writer = new BinaryWriter(File.Create(path));
        var width = floatingPoint ? 4 : 2;
        writer.Write("RIFF"u8);
        writer.Write(46 + 80000 * width);
        writer.Write("WAVEfmt "u8);
        writer.Write(16);
        writer.Write((short)(floatingPoint ? 3 : 1));
        writer.Write((short)1);
        writer.Write(16000);
        writer.Write(16000 * width);
        writer.Write((short)width);
        writer.Write((short)(width * 8));
        writer.Write("LIST"u8);
        writer.Write(1);
        writer.Write((short)0);
        writer.Write("data"u8);
        writer.Write(80000 * width);
        for (var i = 0; i < 80000; i++)
        {
            var sample = i is >= 32000 and < 48000 ? MathF.Sin(i * MathF.PI / 8) * .5f : 0f;
            if (floatingPoint)
            {
                writer.Write(sample);
            }
            else
            {
                writer.Write((short)(sample * short.MaxValue));
            }
        }
        return new("id", "rec", "song", path, "control", 2, 3, 2.5m, 0, 5, 3, [], "rev", null);
    }

    public void Dispose()
    {
        root.Delete(true);
    }
}
