namespace AegiNext.Koumori.Tools.Core;

/// <summary>Optional selection metrics, which may be absent for runs in progress.</summary>
public sealed record RunReport(string Version, int? Seed, int? Epochs, double? F1, double? IoU, string? Quality,
    string? Decision = null, int? Trials = null, double? BaselineF1 = null);
