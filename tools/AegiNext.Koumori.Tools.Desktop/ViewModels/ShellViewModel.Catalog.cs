using AegiNext.Koumori.Tools.Core;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;

namespace AegiNext.Koumori.Tools.Desktop.ViewModels;

internal sealed partial class ShellViewModel
{
    private CancellationTokenSource? matching;
    private bool updatingChoices;
    private MappingInspection? inspection;

    [ObservableProperty]
    private IReadOnlyList<MappingChoice> templates = [MappingChoice.Automatic()];

    [ObservableProperty]
    private MappingChoice? template;

    [ObservableProperty]
    private bool lookingUpTemplate;

    partial void OnTemplateChanged(MappingChoice? value)
    {
        if (!updatingChoices && value is not null)
        {
            ProfilePath = value.Path;
        }
    }

    partial void OnRulesChangedChanged(bool value)
    {
        if (value)
        {
            CancelMatching();
        }
    }

    public void CancelMatching()
    {
        matching?.Cancel();
        matching = null;
        LookingUpTemplate = false;
    }

    private async Task RefreshTemplatesAsync(bool debounce = false)
    {
        CancelMatching();
        if (RulesChanged)
        {
            return;
        }

        using var request = new CancellationTokenSource();
        matching = request;
        LookingUpTemplate = true;
        try
        {
            if (debounce)
            {
                await Task.Delay(180, request.Token);
            }
            await InspectTemplatesAsync(request.Token);
        }
        catch (OperationCanceledException) when (request.IsCancellationRequested)
        {
        }
        catch (Exception exception)
        {
            if (matching == request)
            {
                ShowMessage(exception.Message, true);
            }
        }
        finally
        {
            if (matching == request)
            {
                matching = null;
                LookingUpTemplate = false;
            }
        }
    }

    private async Task InspectTemplatesAsync(CancellationToken token)
    {
        var ass = AssPath.Trim();
        var result = await mappings.InspectAsync(ass, ProfilePath.Trim(), token);
        var profile = result.SelectedPath is null ? null : await mappings.LoadAsync(result.SelectedPath, token);
        token.ThrowIfCancellationRequested();
        inspection = result;
        var automatic = MappingChoice.Automatic(result);
        updatingChoices = true;
        try
        {
            Templates = [automatic, .. result.Profiles.Select(MappingChoice.ForTemplate)];
            Template = result.Selection == "manual" ? Templates.First(item => item.Path == result.SelectedPath) : automatic;
        }
        finally
        {
            updatingChoices = false;
        }
        if (result.Warnings.Count > 0)
        {
            ShowMessage(string.Join(Environment.NewLine, result.Warnings), true);
        }
        Rules.Clear();
        ProfileName = profile?.Name ?? "我的模板";
        foreach (var rule in profile?.Rules ?? [])
        {
            Rules.Add(rule);
        }
        Preview = result.Rows;
        SelectedPreview = Preview.FirstOrDefault();
        SelectedRule = SelectedPreview is null ? Rules.FirstOrDefault() : null;
    }

    private void InputsChanged()
    {
        CancelMatching();
        inspection = null;
        Preview = [];
        if (RulesChanged || IsBusy)
        {
            return;
        }

        Rules.Clear();
        var ass = AssPath.Trim();
        if (ass.Length == 0 || File.Exists(Path.GetFullPath(ass, Root)))
        {
            _ = RefreshTemplatesAsync(debounce: true);
        }
    }

    [RelayCommand]
    private Task SaveLocalAsync() => SaveMappingAsync(null);

    public Task SaveMappingAsync(string? path)
    {
        CancelMatching();
        return ExecuteAsync("正在保存模板…", async token =>
        {
            var profile = new MappingProfile(1, ProfileName.Trim(), Rules.ToArray());
            if (path is null)
            {
                path = await mappings.SaveLocalAsync(profile, inspection?.SelectedPath, token);
            }
            else
            {
                await mappings.SaveAsync(path, profile, overwrite: true, cancellationToken: token);
            }
            ProfilePath = path;
            RulesChanged = false;
            await InspectTemplatesAsync(token);
            ShowMessage("已保存模板并选用于导入" + (Preview.Count > 0 ? "  ·  " + PreviewSummary : ""));
        });
    }
}
