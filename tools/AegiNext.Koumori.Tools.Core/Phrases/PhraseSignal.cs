using System.Buffers.Binary;
using System.Numerics;

namespace AegiNext.Koumori.Tools.Core;

/// <summary>Local waveform extrema and linear-frequency spectral intensities on matching source-time columns.</summary>
public sealed record PhraseSignal(PhraseInterval Range, float[] Peaks, float[] Troughs, byte[] Intensities)
{
    /// <summary>Number of frequency bands, ordered from low to high.</summary>
    public const int BANDS = 64;
    private const int SAMPLE_RATE = 16000;
    private const int FFT_SIZE = 512;
    private static readonly double[] Hann = Enumerable.Range(0, FFT_SIZE)
        .Select(i => .5 - .5 * Math.Cos(Math.Tau * i / FFT_SIZE)).ToArray();
    private static readonly Complex[] Twiddles = Enumerable.Range(0, FFT_SIZE / 2)
        .Select(i => Complex.FromPolarCoordinates(1, -Math.Tau * i / FFT_SIZE)).ToArray();

    /// <summary>Reads the local WAV range for one selected row. No preview files are created.</summary>
    public static PhraseSignal Read(PhraseCase item, int columns, CancellationToken token)
    {
        token.ThrowIfCancellationRequested();
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(columns);
        var original = item.Original();
        var proposal = item.Suggestion() ?? original;
        var left = Math.Min(item.Start, Math.Min(original.Start, proposal.Start));
        var right = Math.Max(item.End, Math.Max(original.End, proposal.End));
        var range = item.Playback(left, right, true);
        using var audio = File.OpenRead(item.AudioPath);
        var (sampleBytes, samples) = ReadHeader(audio);
        var start = (int)Math.Round(range.Start * SAMPLE_RATE);
        var end = (int)Math.Round(range.End * SAMPLE_RATE);
        if (start >= end || end > samples)
        {
            throw new InvalidDataException("原始 WAV 未覆盖当前区间，请核对特征版本。");
        }
        var offset = audio.Position;
        var count = end - start;
        var result = new PhraseSignal(range, new float[columns], new float[columns], new byte[columns * BANDS]);
        var buffer = new byte[checked((FFT_SIZE + count / columns + 1) * sampleBytes)];
        var transform = new Complex[FFT_SIZE];
        for (var x = 0; x < columns; x++)
        {
            token.ThrowIfCancellationRequested();
            var first = start + (int)((long)x * count / columns);
            var last = Math.Max(first + 1, start + (int)((long)(x + 1) * count / columns));
            var origin = first + (last - first) / 2 - FFT_SIZE / 2;
            var a = Math.Max(start, Math.Min(first, origin));
            var b = Math.Min(end, Math.Max(last, origin + FFT_SIZE));
            audio.Position = offset + (long)a * sampleBytes;
            audio.ReadExactly(buffer.AsSpan(0, (b - a) * sampleBytes));
            Array.Clear(transform);
            for (var i = a; i < b; i++)
            {
                var bytes = buffer.AsSpan((i - a) * sampleBytes, sampleBytes);
                var value = sampleBytes == 2 ? BinaryPrimitives.ReadInt16LittleEndian(bytes) / 32768f
                    : BinaryPrimitives.ReadSingleLittleEndian(bytes);
                if (!float.IsFinite(value))
                {
                    throw new InvalidDataException("WAV 包含无效采样。");
                }
                if (i >= first && i < last)
                {
                    result.Peaks[x] = Math.Max(result.Peaks[x], value);
                    result.Troughs[x] = Math.Min(result.Troughs[x], value);
                }
                var bin = i - origin;
                if (bin is >= 0 and < FFT_SIZE)
                {
                    transform[bin] = value * Hann[bin];
                }
            }
            Spectrum(transform, result.Intensities.AsSpan(x * BANDS, BANDS));
        }
        return result;
    }

    private static (int Width, long Samples) ReadHeader(Stream stream)
    {
        using var reader = new BinaryReader(stream, System.Text.Encoding.ASCII, leaveOpen: true);
        if (stream.Length < 12 || reader.ReadUInt32() != 0x46464952)
        {
            throw new InvalidDataException("需要 RIFF WAV 音频。");
        }
        stream.Position = 8;
        if (reader.ReadUInt32() != 0x45564157)
        {
            throw new InvalidDataException("无法读取 WAV 音频头。");
        }
        var width = 0;
        while (stream.Length - stream.Position >= 8)
        {
            var id = reader.ReadUInt32();
            var length = reader.ReadUInt32();
            var next = stream.Position + length;
            if (next > stream.Length)
            {
                throw new InvalidDataException("WAV 音频不完整。");
            }
            if (id == 0x20746D66 && length >= 16)
            {
                var codec = reader.ReadUInt16();
                var channels = reader.ReadUInt16();
                var rate = reader.ReadUInt32();
                stream.Position += 4;
                width = reader.ReadUInt16();
                var bits = reader.ReadUInt16();
                if (rate != SAMPLE_RATE || channels != 1 || (codec, width, bits) is not ((1, 2, 16) or (3, 4, 32)))
                {
                    throw new InvalidDataException("需要 16 kHz 单声道 PCM16 或浮点 WAV。");
                }
            }
            if (id == 0x61746164 && width > 0 && length % width == 0)
            {
                return (width, length / width);
            }
            stream.Position = next + (length & 1);
        }
        throw new InvalidDataException("未找到可用的 WAV 数据。");
    }

    private static void Spectrum(Complex[] data, Span<byte> bands)
    {
        var reversed = 0;
        for (var i = 1; i < data.Length; i++)
        {
            var bit = data.Length >> 1;
            while ((reversed & bit) != 0)
            {
                reversed ^= bit;
                bit >>= 1;
            }
            reversed |= bit;
            if (i < reversed)
            {
                (data[i], data[reversed]) = (data[reversed], data[i]);
            }
        }
        for (var period = 2; period <= data.Length; period *= 2)
        {
            var half = period / 2;
            for (var k = 0; k < data.Length; k += period)
            {
                for (var j = 0; j < half; j++)
                {
                    var pair = Twiddles[j * FFT_SIZE / period] * data[k + j + half];
                    var value = data[k + j];
                    data[k + j + half] = value - pair;
                    data[k + j] = value + pair;
                }
            }
        }
        for (var i = 0; i < data.Length / 2; i++)
        {
            var band = i * BANDS * 2 / data.Length;
            var db = 20 * Math.Log10(Math.Max(1e-8, data[i].Magnitude * 4 / FFT_SIZE));
            bands[band] = Math.Max(bands[band], (byte)Math.Clamp((db + 80) * 255 / 80, 0, 255));
        }
    }
}
