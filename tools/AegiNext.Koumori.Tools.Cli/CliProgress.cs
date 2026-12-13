using AegiNext.Koumori.Tools.Core;

namespace AegiNext.Koumori.Tools.Cli;

internal sealed class CliProgress(TextWriter output) : IProgress<string>, IProgress<SampleImportLog>
{
    /// <summary>直接输出后台工作流日志。</summary>
    public void Report(string value)
    {
        output.WriteLine(value);
    }

    /// <summary>将样本导入日志写入诊断通道。</summary>
    public void Report(SampleImportLog value)
    {
        output.WriteLine(value.Text);
    }
}
