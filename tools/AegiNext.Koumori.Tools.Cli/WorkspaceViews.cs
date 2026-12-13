using AegiNext.Koumori.Tools.Core;
using Terminal.Gui.App;

namespace AegiNext.Koumori.Tools.Cli;

internal sealed class WorkspaceViews(IApplication app, string root)
{
    private readonly TrainingWorkspace workspace = new(root);

    internal void Samples()
    {
        TerminalViews.ShowRows(app, "样本库", async token =>
        {
            var snapshot = await workspace.ReadAsync(token).ConfigureAwait(false);
            return
            [
                $"当前模型 {snapshot.ModelVersion}    样本 {snapshot.Samples.Count}    已准备特征 {snapshot.Prepared.Count} 版",
                .. snapshot.Samples.Select(Sample)
            ];
        });
    }

    internal static string Sample(SampleEntry item)
    {
        if (item.Coverage == "quarantined")
        {
            return $"已隔离  {item.Title}  {item.QuarantineReason ?? "原因未知"}  {item.MediaPath}  {item.AssPath}";
        }
        return $"{item.Coverage}  {item.Events} 条  待定 {item.PendingEvents}  音轨 {item.AudioStreamIndex}  " +
            $"{item.DurationSeconds:F2}s  {item.Title}  {item.MediaPath}  {item.AssPath}";
    }

    internal void Analyses()
    {
        TerminalViews.Browse<string>(app, "样本分析 · 选择版本",
            async token => (await workspace.ReadAsync(token).ConfigureAwait(false)).Analyses,
            version => version, version =>
            {
                TerminalViews.ShowRows(app, $"样本分析 · {version}", async token =>
                {
                    var report = await workspace.ReadAnalysisAsync(version, token).ConfigureAwait(false);
                    return
                    [
                        $"样本 {report.PairCount}  部分已校 {report.PartialCount}  已校 {report.KnownSeconds / 3600:F2} 小时  " +
                        $"对白 {report.SpeechEvents}  演唱 {report.SingingEvents}  待定 {report.PendingEvents}",
                        .. report.Recordings.Select(item =>
                            $"{item.Coverage}  已校 {item.Events}  排除 {item.ExcludedEvents}  范围外 {item.OutsideCoverage}  " +
                            $"待定 {item.PendingEvents}  重叠 {(item.HasOverlapCounts ? item.OverlapEvents : "—")}  {item.Title}"),
                        .. report.Recordings.SelectMany(item => item.Pending.Select(issue =>
                            $"{item.Title}  L{issue.Line}  {issue.Start:0.00}–{issue.End:0.00}s  {issue.Reason}  {issue.Style}  {issue.Text}"))
                    ];
                });
            });
    }

    internal void Runs()
    {
        TerminalViews.Browse<string>(app, "训练结果 · 选择版本",
            async token => (await workspace.ReadAsync(token).ConfigureAwait(false)).Runs,
            version => version, version =>
            {
                TerminalViews.ShowRows(app, $"训练结果 · {version}", async token =>
                {
                    var run = await workspace.ReadRunAsync(version, token).ConfigureAwait(false);
                    return
                    [
                        $"选模结果    {run.Decision ?? "—"}",
                        $"试验次数    {run.Trials?.ToString() ?? "—"}",
                        $"基准 F1     {run.BaselineF1?.ToString("P2") ?? "—"}",
                        $"验收状态    {run.Quality ?? "—"}",
                        $"随机种子    {run.Seed?.ToString() ?? "—"}",
                        $"训练轮数    {run.Epochs?.ToString() ?? "—"}",
                        $"选模 F1     {run.F1?.ToString("P2") ?? "—"}",
                        $"选模 IoU    {run.IoU?.ToString("P2") ?? "—"}"
                    ];
                });
            });
    }
}
