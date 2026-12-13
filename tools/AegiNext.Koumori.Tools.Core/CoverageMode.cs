namespace AegiNext.Koumori.Tools.Core;

/// <summary>Requires an explicit editorial declaration of the sample's checked coverage.</summary>
public enum CoverageMode
{
    /// <summary>No coverage decision has been made; import is not permitted.</summary>
    Unspecified,

    /// <summary>The entire recording has been checked.</summary>
    FullyChecked,

    /// <summary>Only the intervals in an accompanying JSON file have been checked.</summary>
    CheckedRanges
}
