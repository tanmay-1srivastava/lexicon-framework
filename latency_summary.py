"""
Median latency per turn for every baseline run.

Finds every eval report under BASELINES_DIR (zero-shot and few-shot, thinking
on and off, every model, both tasks) and writes:

  latency_summary.csv         one row per run: median / mean latency per turn
                              over all turns, median of the per-conversation
                              medians, number of turns and conversations
  latency_per_conversation.csv one row per conversation per run

and prints the summary table.

Run:
    python latency_summary.py                      # all runs in BASELINES_DIR
    python latency_summary.py path/to/report.json  # or specific report files / folders
"""

import csv
import json
import statistics
import sys
from pathlib import Path

BASELINES_DIR = Path("/lustre/nvwulf/scratch/ambasu/lexicon-framework/baselines")
OUT_DIR = BASELINES_DIR

REPORT_NAMES = {
    "eval_detection_report.json": "local resolution",
    "eval_info_gap_report.json": "info gap",
}


def find_reports(args):
    if not args:
        return sorted(p for name in REPORT_NAMES for p in BASELINES_DIR.rglob(name))
    reports = []
    for a in args:
        p = Path(a)
        if p.is_dir():
            reports += [q for name in REPORT_NAMES for q in p.rglob(name)]
        else:
            reports.append(p)
    return sorted(reports)


def describe(path, report):
    cfg = report.get("configuration", {})
    folder = path.parent.name
    text = folder.lower()

    task = REPORT_NAMES.get(path.name)
    if task is None:          # renamed / uploaded copies: guess from the content
        sample = json.dumps(report.get("overall", {}))
        task = "local resolution" if "ambiguit" in sample else "info gap"

    model = cfg.get("qwen_model") or cfg.get("model") or cfg.get("chat_model") or folder
    think = cfg.get("think")
    if think is None:
        think = "thinking" in text
    few_shot = "few_shot" in cfg or "fewshot" in text
    return {
        "run_folder": folder,
        "task": task,
        "model": model,
        "shots": "few-shot" if few_shot else "zero-shot",
        "thinking": "on" if think else "off",
    }


def file_label(row):
    src = row.get("source_file") or row.get("file") or row.get("dataset_id") or ""
    return Path(src).name if src else ""


def main():
    reports = find_reports(sys.argv[1:])
    if not reports:
        sys.exit(f"No eval reports found under {BASELINES_DIR}")

    summary, per_conv = [], []
    for path in reports:
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"Skipping {path}: {exc}")
            continue

        info = describe(path, report)
        lat = report.get("latency_compute", {})
        files = report.get("per_file", [])

        conv_medians = [f["median_latency_per_turn_s"] for f in files
                        if f.get("median_latency_per_turn_s") is not None]
        median_all = lat.get("median_latency_per_turn_s")
        mean_all = lat.get("mean_latency_per_turn_s")

        summary.append({
            **info,
            "conversations": len(files),
            "turns": lat.get("number_of_turn_calls"),
            "median_latency_per_turn_s": median_all,
            "mean_latency_per_turn_s": mean_all,
            "median_of_conversation_medians_s": (
                statistics.median(conv_medians) if conv_medians else None),
            "min_conversation_median_s": min(conv_medians) if conv_medians else None,
            "max_conversation_median_s": max(conv_medians) if conv_medians else None,
            "report": str(path),
        })

        for f in files:
            per_conv.append({
                **info,
                "conversation": file_label(f),
                "turns": f.get("number_of_turn_calls"),
                "median_latency_per_turn_s": f.get("median_latency_per_turn_s"),
                "mean_latency_per_turn_s": f.get("mean_latency_per_turn_s"),
            })

    order = {"local resolution": 0, "info gap": 1}
    summary.sort(key=lambda r: (order.get(r["task"], 9), r["shots"], r["model"], r["thinking"]))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, rows in (("latency_summary.csv", summary),
                       ("latency_per_conversation.csv", per_conv)):
        out = OUT_DIR / name
        with out.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    def fmt(x):
        return f"{x:8.2f}" if isinstance(x, (int, float)) else f"{'-':>8}"

    print(f"\n{'task':<17}{'shots':<10}{'model':<24}{'think':<6}"
          f"{'convs':>6}{'turns':>7}{'median s':>10}{'mean s':>9}{'conv-med s':>11}")
    print("-" * 100)
    for r in summary:
        print(f"{r['task']:<17}{r['shots']:<10}{str(r['model'])[:23]:<24}{r['thinking']:<6}"
              f"{r['conversations']:>6}{str(r['turns'] or '-'):>7}"
              f"  {fmt(r['median_latency_per_turn_s'])}{fmt(r['mean_latency_per_turn_s'])}"
              f"   {fmt(r['median_of_conversation_medians_s'])}")
    print(f"\nmedian s    = median latency over all turns of all conversations")
    print(f"conv-med s  = median of each conversation's median latency")
    print(f"\nSaved: {OUT_DIR / 'latency_summary.csv'}")
    print(f"       {OUT_DIR / 'latency_per_conversation.csv'}")


if __name__ == "__main__":
    main()
