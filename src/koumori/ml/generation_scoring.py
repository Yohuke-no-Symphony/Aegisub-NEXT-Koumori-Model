"""One-to-one timing diagnostics for a frozen generation comparison."""

from __future__ import annotations

import hashlib
import json
from html import escape
from pathlib import Path

import numpy as np

from .decoder_sweep import measure
from .export import file_hash
from .frontend import save_json
from .metrics import interval_metrics, overlap_edges

_METHODS = ("default", "local")
_COMPARISON = {"unchanged": "", "recovered": "恢复配对", "lost": "丢失配对", "improved": "边界改善", "regressed": "边界退化"}
_LABELS = {
    "uncovered": "漏检", "unmatched": "未配对", "split": "拆分", "merge": "合并",
    "start_evidence_missing": "起点概率不足", "end_evidence_missing": "终点概率不足",
    "start_peak_present": "起点附近有信号", "end_peak_present": "终点附近有信号",
}


def _reference(data: bytes, duration: float) -> list[dict]:
    items = json.loads(data)
    if not isinstance(items, list) or not items:
        raise ValueError("Expected a non-empty reference interval array.")
    result = []
    for item in items:
        if not isinstance(item, dict) or any(type(item.get(k)) not in (int, float) for k in ("start", "end")):
            raise ValueError("Expected numeric reference start/end in seconds.")
        if not 0 <= item["start"] < item["end"] <= duration + 1e-8:
            raise ValueError("Reference must lie within the complete PCM duration.")
        result.append({"start": item["start"], "end": item["end"]})
    return result


def _lines(reference: list[dict], segments: list[dict], metrics: dict, values: np.ndarray, config: dict) -> list[dict]:
    pairs = dict(metrics["matches"])
    overlaps = [[] for _ in reference]
    for row, col in zip(*overlap_edges(reference, segments), strict=True):
        overlaps[row].append(int(col))
    uncovered, splits, merges = (set(metrics[k]) for k in ("uncovered", "splits", "merges"))
    lines = []
    for i, gold in enumerate(reference):
        index = pairs.get(i)
        reasons = []
        if index is None:
            reasons.append("uncovered" if i in uncovered else "unmatched")
        if i in splits:
            reasons.append("split")
        if merges.intersection(overlaps[i]):
            reasons.append("merge")
        line = {"reference": i, "prediction": index, "overlaps": overlaps[i], "reasons": reasons}
        for channel, edge in ((1, "start"), (2, "end")):
            frame = gold[edge] * 100
            begin, end = max(0, int(np.ceil(frame - 25 - 1e-8))), int(np.floor(frame + 25 + 1e-8)) + 1
            peak = float(np.max(values[begin:end, :, channel]))
            error = (segments[index][edge] - gold[edge]) * 1000 if index is not None else None
            line[edge + "_peak_250ms"] = peak
            line[edge + "_error_ms"] = error
            if error is None or abs(error) > 250 + 1e-5:
                reasons.append(edge + ("_peak_present" if peak >= config[edge + "Threshold"] else "_evidence_missing"))
        lines.append(line)
    return lines


def _trial(reference: list[dict], segments: list[dict], values: np.ndarray, config: dict) -> dict:
    metrics = measure(reference, segments)
    start, end = min(item["start"] for item in reference), max(item["end"] for item in reference)
    window = [i for i, item in enumerate(segments) if item["start"] < end and item["end"] > start]
    scores = interval_metrics(reference, [segments[i] for i in window])
    metrics.update(window_count=len(window), **{k: scores[k] for k in ("mean_iou", "f1_50ms", "f1_100ms", "matches_50ms")})
    lines = _lines(reference, segments, metrics, values, config)
    outside = sorted(set(window).difference(j for line in lines for j in line["overlaps"]))
    return {"metrics": metrics, "lines": lines, "unmarked_predictions": outside, "segments": segments}


def _boundary_change(baseline: dict, current: dict) -> str:
    """Compare total absolute start and end error; unmatched intervals have no fabricated timing penalty."""
    if baseline["start_error_ms"] is None:
        return "unchanged" if current["start_error_ms"] is None else "recovered"
    if current["start_error_ms"] is None:
        return "lost"
    change = sum(abs(current[k]) - abs(baseline[k]) for k in ("start_error_ms", "end_error_ms"))
    if abs(change) < 1e-6:
        return "unchanged"
    return "improved" if change < 0 else "regressed"


def _record(record: dict, models: list[dict], path: Path, output: Path) -> dict:
    data = path.read_bytes()
    reference = _reference(data, record["samples"] / 16000)
    predictions = []
    for i, (model, item) in enumerate(zip(models, record["predictions"], strict=True)):
        probability_file = output / item["probabilities"]
        if (probability_file.parent != output or probability_file.name != f"{record['pcm_sha256']}-{i}.npy"
                or probability_file.is_symlink() or file_hash(probability_file) != item["probabilities_sha256"]):
            raise ValueError("Frozen probability path or hash mismatch.")
        values = np.load(probability_file, allow_pickle=False, mmap_mode="r")
        if values.shape != ((record["samples"] + 159) // 160, model["slots"], 3) or values.dtype != np.float32:
            raise ValueError("Frozen probabilities do not match the PCM.")
        profile = model["decoder"]["profiles"]["default"]
        predictions.append({"model_id": model["model_id"], "changes": item["changes"],
                            **{key: _trial(reference, item[key], values, profile) for key in _METHODS}})
    baseline = predictions[0]["default"]["lines"]
    for prediction in predictions:
        for key in _METHODS:
            for original, line in zip(baseline, prediction[key]["lines"], strict=True):
                line["boundary_change"] = _boundary_change(original, line)
    return {"audio": record["audio"], "pcm_sha256": record["pcm_sha256"], "reference": reference,
            "reference_file": path.name, "reference_sha256": hashlib.sha256(data).hexdigest(),
            "predictions": predictions}


def _comparison_html(report: dict) -> str:
    html = ['''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>Koumori 自动打轴对照</title>
<style>body{font:15px/1.5 system-ui;color:#172734;margin:32px}table{border-collapse:collapse;min-width:100%}
th,td{padding:7px 12px;border:1px solid #d5dfe6;text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
th{background:#edf4fa}tr:nth-child(even){background:#f7fafb}.flag{color:#973f18}summary{cursor:pointer}
details{margin:16px 0;overflow:auto}small{display:block;color:#546679}</style><h1>Koumori 自动打轴对照</h1>
<p>各行以秒显示参考和预测的起止，括号内为起止偏差毫秒数。正值表示偏晚。时间窗取参考首尾之间，
未标注片段可能含真实背景人声。改善和退化按两端绝对误差之和相对首个模型默认结果计算。双端命中按 ±250 ms 独立进行一对一匹配，逐句偏差使用有效交叠匹配。</p>''']
    for record in report["recordings"]:
        html.append(f'<h2>{escape(record["audio"])} · {escape(record["reference_file"])}</h2>')
        html.append('<table><tr><th>模型</th><th>解码</th><th>窗内候选</th><th>覆盖</th><th>双端命中</th>'
                    '<th>F1@50 ms</th><th>拆分</th><th>合并</th><th>漏检</th><th>间隙秒数</th></tr>')
        trials = []
        for model in record["predictions"]:
            for key, label in zip(_METHODS, ("默认", "局部实验"), strict=True):
                trials.append(model[key])
                metrics = model[key]["metrics"]
                html.append(f'<tr><td>{escape(model["model_id"])}</td><td>{label}</td>'
                            f'<td>{metrics["window_count"]}</td><td>{metrics["coverage"]:.2%}</td>'
                            f'<td>{metrics["both_250ms"]}/{len(record["reference"])}</td>'
                            f'<td>{metrics["f1_50ms"]:.2%}</td><td>{len(metrics["splits"])}</td>'
                            f'<td>{len(metrics["merges"])}</td><td>{len(metrics["uncovered"])}</td>'
                            f'<td>{metrics["extra_seconds"]:.2f}</td></tr>')
        html.append('</table><details><summary>逐句偏差及边缘证据</summary><table><tr><th>参考</th>')
        for i, _ in enumerate(record["predictions"], start=1):
            html.append(f'<th>模型 {i} 默认</th><th>模型 {i} 局部实验</th>')
        html.append('</tr>')
        for i, interval in enumerate(record["reference"]):
            html.append(f'<tr><th>{i+1} · {interval["start"]:.3f}–{interval["end"]:.3f}</th>')
            for trial in trials:
                line = trial["lines"][i]
                change = _COMPARISON[line["boundary_change"]]
                reason = "、".join(filter(None, [change, *(_LABELS[tag] for tag in line["reasons"])]))
                value = "—"
                if line["prediction"] is not None:
                    segment = trial["segments"][line["prediction"]]
                    value = (f'{segment["start"]:.3f}–{segment["end"]:.3f} '
                             f'({line["start_error_ms"]:+.0f}, {line["end_error_ms"]:+.0f})')
                html.append(f'<td>{value}<small class="flag">{reason}</small></td>')
            html.append('</tr>')
        html.append('</table></details>')
    return "".join(html) + "</html>"


def score_predictions(output: Path, reference: list[Path]) -> dict:
    """Open references only once the entire batch has been saved. Reject altered freezes or repeated scoring."""
    report_path, html_path = output / "report.json", output / "report.html"
    if any(p.exists() or p.is_symlink() for p in (report_path, html_path)):
        raise FileExistsError("Use a fresh comparison directory.")
    payload = (output / "frozen.json").read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if digest != (output / "frozen.sha256").read_text(encoding="ascii").strip():
        raise ValueError("Frozen prediction hash mismatch.")
    frozen = json.loads(payload)
    if len(reference) != len(frozen["recordings"]):
        raise ValueError("Expected one reference per frozen recording.")
    records = [_record(record, frozen["models"], ref, output)
               for record, ref in zip(frozen["recordings"], reference, strict=True)]
    distinct = len({record["pcm_sha256"] for record in records})
    summary = {"output": str(output), "model_count": len(frozen["models"]), "reference_count": len(records),
               "distinct_pcm_count": distinct,
               "frozen_sha256": digest, "models": []}
    for i, model in enumerate(frozen["models"]):
        scores = {"model_id": model["model_id"], "schema": model["schema"]}
        for key in _METHODS:
            if distinct != len(records):
                scores[key] = {"macro_f1_50ms": None, "both_250ms": None, "reference_intervals": None,
                               "reason": "multiple_references_for_same_pcm"}
                continue
            metrics = [rec["predictions"][i][key]["metrics"] for rec in records]
            scores[key] = {"macro_f1_50ms": float(np.mean([m["f1_50ms"] for m in metrics])),
                           "both_250ms": sum(m["both_250ms"] for m in metrics),
                           "reference_intervals": sum(len(rec["reference"]) for rec in records)}
        summary["models"].append(scores)
    report = {"summary": summary, "recordings": records}
    save_json(report_path, report)
    html_path.write_text(_comparison_html(report), encoding="utf-8")
    return summary
