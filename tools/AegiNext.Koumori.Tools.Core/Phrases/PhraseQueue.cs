using System.Text.Json.Serialization;

namespace AegiNext.Koumori.Tools.Core;

/// <summary>Detected issues for one audited, prepared corpus version.</summary>
public sealed record PhraseQueue(string Version, IReadOnlyList<PhraseCase> Cases,
    [property: JsonPropertyName("evaluation_protocol")] string? EvaluationProtocol = null);
