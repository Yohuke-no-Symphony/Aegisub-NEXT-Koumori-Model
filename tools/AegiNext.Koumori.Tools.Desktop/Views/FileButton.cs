using AegiNext.Koumori.Tools.Core;
using AegiNext.Koumori.Tools.Desktop.ViewModels;
using Avalonia.Controls;
using Avalonia.Platform.Storage;

namespace AegiNext.Koumori.Tools.Desktop.Views;

internal sealed class FileButton : Button
{
    protected override Type StyleKeyOverride => typeof(Button);

    protected override async void OnClick()
    {
        base.OnClick();
        if (DataContext is not ShellViewModel vm || TopLevel.GetTopLevel(this) is not { } owner)
        {
            return;
        }
        var storage = owner.StorageProvider;
        try
        {
            var json = new FilePickerFileType("JSON") { Patterns = ["*.json"] };
            if (Tag is "save")
            {
                var target = await storage.SaveFilePickerAsync(new()
                {
                    Title = "保存可复用的映射模板",
                    FileTypeChoices = [json],
                    DefaultExtension = "json",
                    SuggestedFileName = Path.GetFileName(vm.ProfileName) + ".json",
                    ShowOverwritePrompt = true
                });
                if (target?.TryGetLocalPath() is { } path)
                {
                    await vm.SaveMappingAsync(path);
                }
                return;
            }
            if (Tag is "encoder")
            {
                var folders = await storage.OpenFolderPickerAsync(new() { Title = "选择编码器目录" });
                if (folders.FirstOrDefault()?.TryGetLocalPath() is { } path)
                {
                    vm.EncoderPackage = path;
                }
                return;
            }

            var filter = Tag switch
            {
                "media" => new FilePickerFileType("音视频") { Patterns = SampleFileSelection.MediaExtensions.Select(ext => "*" + ext).ToArray() },
                "ass" => new FilePickerFileType("ASS") { Patterns = ["*.ass"] },
                _ => json
            };
            var files = await storage.OpenFilePickerAsync(new() { FileTypeFilter = [filter] });
            if (files.FirstOrDefault()?.TryGetLocalPath() is not { } file)
            {
                return;
            }
            switch (Tag)
            {
                case "ranges":
                    vm.RangesPath = file;
                    break;
                case "profile":
                    vm.ProfilePath = file;
                    break;
                default:
                    vm.PickPair([file]);
                    break;
            }
        }
        catch (Exception exception)
        {
            vm.ShowMessage(exception.Message, true);
        }
    }
}
