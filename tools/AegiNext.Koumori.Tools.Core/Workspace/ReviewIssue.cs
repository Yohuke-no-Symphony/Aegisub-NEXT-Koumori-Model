namespace AegiNext.Koumori.Tools.Core;

/// <summary>One unresolved ASS interval with evidence from the report's source document.</summary>
public sealed record ReviewIssue(int Line, double Start, double End, string Reason, string Style, string Actor, string Text);
