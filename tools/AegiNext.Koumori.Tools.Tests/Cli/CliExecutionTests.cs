using System.Text.Json;
using AegiNext.Koumori.Tools.Cli;
using AegiNext.Koumori.Tools.Core;

namespace AegiNext.Koumori.Tools.Tests.Cli;

public sealed class CliExecutionTests : IDisposable
{
    private readonly DirectoryInfo root = Directory.CreateTempSubdirectory("koumori-cli-");

    public CliExecutionTests()
    {
        root.CreateSubdirectory("scripts");
        root.CreateSubdirectory("configs");
        File.WriteAllText(Path.Combine(root.FullName, "scripts", "koumori.ps1"), "throw 'Unexpected invocation'");
        File.WriteAllText(Path.Combine(root.FullName, "configs", "corpus.json"), "{}");
    }

    [Theory]
    [InlineData("jobs")]
    [InlineData("workspace")]
    public async Task ReadCommandsWorkWithoutATerminalOrSideEffects(string verb)
    {
        using var output = new StringWriter();
        using var errors = new StringWriter();
        var command = CliArguments.Parse(["--project", root.FullName, verb]);
        var code = await Program.ExecuteAsync(command, output, errors, TestContext.Current.CancellationToken);

        Assert.Equal(0, code);
        Assert.Empty(errors.ToString());
        using var document = JsonDocument.Parse(output.ToString());
        var array = verb == "jobs" ? document.RootElement : document.RootElement.GetProperty("samples");
        Assert.Equal(0, array.GetArrayLength());
        Assert.False(Directory.Exists(Path.Combine(root.FullName, "artifacts")));
    }

    [Fact]
    public async Task CancellingAMissingJobIsExplicitAndDoesNotLaunchTheWorkflow()
    {
        using var output = new StringWriter();
        using var errors = new StringWriter();
        var command = CliArguments.Parse(["cancel", Guid.NewGuid().ToString("N"), "--project", root.FullName]);
        var code = await Program.ExecuteAsync(command, output, errors, TestContext.Current.CancellationToken);
        Assert.Equal(1, code);
        using var document = JsonDocument.Parse(output.ToString());
        Assert.False(document.RootElement.GetProperty("requested").GetBoolean());
        Assert.False(Directory.Exists(Path.Combine(root.FullName, "artifacts")));
    }

    [Fact]
    public void ExplicitImportKeepsTheMappingFileAndDistinguishesUnspecifiedStreamFromZero()
    {
        var path = root.FullName;
        foreach (var name in new[] { "一首歌.wav", "一首歌.ass", "映射 1.json" })
        {
            File.WriteAllText(Path.Combine(path, name), "");
        }
        var arguments = CliArguments.Parse(["--project", path, "import", "--video", "一首歌.wav",
            "--mapping-profile", "映射 1.json", "--use-selected-media", "--fully-checked"]);
        var form = new SampleImportForm(arguments.Import!);
        var request = form.CreateRequest();
        Assert.Null(request.AudioStreamIndex);
        Assert.Equal(Path.Combine(path, "一首歌.ass"), request.AssPath);
        Assert.Equal(Path.Combine(path, "映射 1.json"), request.MappingProfile);
        Assert.True(request.UseSelectedMedia);
        form.AudioStreamIndex = "0";
        Assert.Equal(0, form.CreateRequest().AudioStreamIndex);
        form.Coverage = CoverageMode.Unspecified;
        Assert.Throws<ArgumentException>(() => form.CreateRequest());
        Assert.False(Directory.Exists(Path.Combine(path, "artifacts")));
    }

    public void Dispose()
    {
        root.Delete(true);
    }
}
