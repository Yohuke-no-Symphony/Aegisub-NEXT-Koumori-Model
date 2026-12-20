namespace AegiNext.Koumori.Tools.Core;

/// <summary>A predicted half-open speech interval in source audio seconds.</summary>
public sealed record PhraseInterval(decimal Start, decimal End);
