using System.Globalization;
using Avalonia.Data.Converters;

namespace AegiNext.Koumori.Tools.Desktop.Views;

internal sealed class MappingLabelConverter : IValueConverter
{
    public object? Convert(object? value, Type targetType, object? parameter, CultureInfo culture)
    {
        return value switch
        {
            "speech" => "对白",
            "singing" => "演唱",
            "unknown" => "未分类",
            "primary" => "主字幕",
            "translation" => "配对译文",
            "ignore" => "忽略",
            "pending" => "待复核",
            "unmapped" => "未映射",
            "conflict" => "规则冲突",
            "mapped" => "已映射",
            _ => value
        };
    }

    public object ConvertBack(object? value, Type targetType, object? parameter, CultureInfo culture)
    {
        throw new NotSupportedException();
    }
}
