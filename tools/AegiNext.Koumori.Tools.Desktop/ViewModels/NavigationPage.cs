namespace AegiNext.Koumori.Tools.Desktop.ViewModels;

internal sealed record NavigationPage(string Key, string Title, string Icon)
{
    public Avalonia.Media.Geometry Glyph { get; } = Avalonia.Media.Geometry.Parse(Icon);
}
