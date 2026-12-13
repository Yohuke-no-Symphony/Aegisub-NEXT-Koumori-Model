using System.Collections.ObjectModel;
using AegiNext.Koumori.Tools.Core;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;

namespace AegiNext.Koumori.Tools.Desktop.ViewModels;

internal sealed partial class ShellViewModel
{
    public ObservableCollection<MappingRule> Rules { get; } = [];
    public IReadOnlyList<string> Domains { get; } = ["speech", "singing", "unknown"];
    public IReadOnlyList<string> Usages { get; } = ["primary", "translation", "ignore", "pending"];

    [ObservableProperty]
    private string profileName = "我的模板";
    [ObservableProperty]
    private bool rulesChanged;

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(PreviewSummary))]
    private IReadOnlyList<MappingPreviewRow> preview = [];

    public string PreviewSummary => Preview.Count == 0 ? "选择已校 ASS 后扫描样式" :
        $"{Preview.Count} 种组合  ·  {Preview.Sum(item => item.Status == "mapped" ? item.UnpairedTranslations : item.Count)} 行待复核";

    [ObservableProperty]
    private MappingPreviewRow? selectedPreview;
    [ObservableProperty]
    private MappingRule? selectedRule;
    [ObservableProperty]
    private string styleName = "";
    [ObservableProperty]
    private string actor = "*";
    [ObservableProperty]
    private string effect = "*";
    [ObservableProperty]
    private string role = "";
    [ObservableProperty]
    private string language = "";
    [ObservableProperty]
    private string ruleDomain = "unknown";
    [ObservableProperty]
    private string usage = "pending";
    [ObservableProperty]
    private bool group;

    partial void OnSelectedPreviewChanged(MappingPreviewRow? value)
    {
        if (value is not null)
        {
            SelectedRule = null;
            FillRule(value.Suggestion with
            {
                Style = value.Style,
                Actor = value.Actor,
                Effect = value.Effect,
                Usage = value.Status == "mapped" ? value.Suggestion.Usage : "pending"
            });
        }
    }

    partial void OnSelectedRuleChanged(MappingRule? value)
    {
        if (value is not null)
        {
            SelectedPreview = null;
            FillRule(value);
        }
    }

    private void FillRule(MappingRule rule)
    {
        StyleName = rule.Style;
        Actor = rule.Actor ?? "*";
        Effect = rule.Effect ?? "*";
        Role = rule.Role;
        Language = rule.Language;
        RuleDomain = rule.Domain;
        Usage = rule.Usage;
        Group = rule.Group;
    }

    [RelayCommand]
    private void ApplyRule()
    {
        if (string.IsNullOrWhiteSpace(StyleName))
        {
            ShowMessage("请先选择样式，或输入 * 匹配任意样式。", true);
            return;
        }

        var rule = new MappingRule(StyleName, Actor == "*" ? null : Actor, Effect == "*" ? null : Effect,
            Role, RuleDomain, Language, Usage, Group);
        var match = Rules.FirstOrDefault(item =>
            item.Style == rule.Style && item.Actor == rule.Actor && item.Effect == rule.Effect);
        if (SelectedRule is not null && match is not null && match != SelectedRule)
        {
            ShowMessage("草稿中已有相同条件的规则，请选择对应规则进行编辑。", true);
            return;
        }
        var previous = SelectedRule ?? match;
        if (previous is null)
        {
            Rules.Add(rule);
        }
        else
        {
            Rules[Rules.IndexOf(previous)] = rule;
        }
        SelectedRule = rule;
        RulesChanged = true;
        ShowMessage("已更新草稿，保存模板后可重新扫描验证。");
    }

    [RelayCommand]
    private void RemoveRule()
    {
        if (SelectedRule is { } rule)
        {
            Rules.Remove(rule);
            SelectedRule = null;
            RulesChanged = true;
        }
    }

    [RelayCommand]
    private void ClearRules()
    {
        CancelMatching();
        inspection = null;
        Rules.Clear();
        ProfileName = "我的模板";
        ProfilePath = "";
        RulesChanged = false;
        CancelMatching();
        Template = Templates.FirstOrDefault();
        Preview = [];
        FillRule(new("", null, null, "", "unknown", "", "pending", false));
        ShowMessage("已清空模板草稿，磁盘文件保留。");
    }

    [RelayCommand]
    private async Task ScanAsync()
    {
        if (RulesChanged)
        {
            ShowMessage("请先保存当前规则，再扫描确认结果。", true);
            return;
        }

        CancelMatching();
        await ExecuteAsync("正在扫描 ASS…", async token =>
        {
            Navigate("mapping");
            await InspectTemplatesAsync(token);
            ShowMessage(Preview.Count == 0 ? $"可用模板  ·  {Templates.Count - 1}" : PreviewSummary);
        });
    }
}
