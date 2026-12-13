namespace AegiNext.Koumori.Tools.Core;

/// <summary>Runs the existing project workflow without independently copying or changing sample data.</summary>
public interface ISampleImportService
{
    /// <summary>Imports one explicitly checked pair, streaming output and supporting process-tree cancellation.</summary>
    Task<SampleImportResult> ImportAsync(
        SampleImportRequest request,
        IProgress<SampleImportLog>? progress = null,
        CancellationToken cancellationToken = default);
}
