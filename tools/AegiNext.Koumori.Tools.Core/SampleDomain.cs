namespace AegiNext.Koumori.Tools.Core;

/// <summary>Declares how the checked sample's vocal domain is interpreted.</summary>
public enum SampleDomain
{
    /// <summary>Retains the backend's ASS style based domain interpretation.</summary>
    Unknown,

    /// <summary>Declares all checked intervals as speech.</summary>
    Speech,

    /// <summary>Declares all checked intervals as singing.</summary>
    Singing,

    /// <summary>Retains per-interval ASS style domains for a mixed recording.</summary>
    Mixed
}
