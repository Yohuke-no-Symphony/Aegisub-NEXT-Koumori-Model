using System.Globalization;
using AegiNext.Koumori.Tools.Core;

namespace AegiNext.Koumori.Tools.Cli;

internal static class PhraseOptions
{
    internal static CliArguments Parse(string command, string project, Dictionary<string, string> options)
    {
        var version = Required("--version");
        var blind = options.Remove("--blind");
        PhraseReview? review = null;
        if (command == "phrase-review")
        {
            review = CreateReview(Required("--case-id"), Required("--revision"), Required("--decision"),
                Required("--start"), Required("--end"), Required("--time"), Required("--slot"));
        }
        if (options.Count != 0)
        {
            throw new ArgumentException($"命令 {command} 不支持参数 {options.Keys.First()}。");
        }
        return new(review is null ? CliMode.PhraseList : CliMode.PhraseReview, project, Identifier: version,
            Review: review, Blind: blind);

        string Required(string name)
        {
            return options.Remove(name, out var value) ? value : throw new ArgumentException($"请指定 {name}。");
        }
    }

    internal static PhraseReview CreateReview(string id, string revision, string decision,
        string start, string end, string time, string slot)
    {
        if (!int.TryParse(slot, NumberStyles.None, CultureInfo.InvariantCulture, out var channel))
        {
            throw new ArgumentException("声部编号应为非负整数。");
        }
        var review = new PhraseReview(id, revision, decision, Seconds(start), Seconds(end), Seconds(time), channel);
        review.Validate();
        return review;
    }

    internal static decimal Seconds(string value)
    {
        return decimal.TryParse(value, NumberStyles.Float, CultureInfo.InvariantCulture, out var parsed)
            ? parsed : throw new ArgumentException("请以秒为单位填写时间，小数点使用英文句点。");
    }
}
