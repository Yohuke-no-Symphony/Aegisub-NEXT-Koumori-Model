namespace AegiNext.Koumori.Tools.Core;

/// <summary>Describes one import through the existing PowerShell AddSample workflow.</summary>
/// <param name="ProjectRoot">Training project containing scripts/koumori.ps1 and configs/corpus.json.</param>
/// <param name="VideoPath">Existing audio or video file; relative paths use ProjectRoot.</param>
/// <param name="AssPath">Existing checked ASS file; relative paths use ProjectRoot.</param>
/// <param name="Title">Sample title, subject to the backend's portable directory-name validation.</param>
/// <param name="Domain">Editorial vocal-domain declaration.</param>
/// <param name="Coverage">Explicit checked-coverage declaration.</param>
/// <param name="CheckedRangesPath">Existing coverage JSON file when Coverage is CheckedRanges.</param>
/// <param name="ReplaceAss">Explicitly permits revising an already registered sample's ASS and metadata.</param>
/// <param name="PowerShellPath">Optional explicit pwsh executable path or command name.</param>
/// <param name="AudioStreamIndex">Optional absolute FFmpeg stream index.</param>
/// <param name="MappingProfile">Optional JSON rule template to snapshot for this registration.</param>
/// <param name="UseSelectedMedia">Explicitly accepts checked media in place of stale ASS references.</param>
public sealed record SampleImportRequest(
    string ProjectRoot,
    string VideoPath,
    string AssPath,
    string Title,
    SampleDomain Domain,
    CoverageMode Coverage,
    string? CheckedRangesPath = null,
    bool ReplaceAss = false,
    string? PowerShellPath = null,
    int? AudioStreamIndex = null,
    string? MappingProfile = null,
    bool UseSelectedMedia = false);
