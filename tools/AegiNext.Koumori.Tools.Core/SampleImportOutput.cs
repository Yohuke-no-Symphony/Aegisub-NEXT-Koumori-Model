namespace AegiNext.Koumori.Tools.Core;

internal sealed record SampleImportOutput(string Status, string VideoPath, string AssPath, int? AudioStreamIndex,
    int PendingEvents, int? SupervisedEvents);
