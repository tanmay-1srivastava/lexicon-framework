"""
Sentence similarity + TPR / FPR for the Qwen ambiguity-DETECTION predictions.
(No similarity threshold.)

Input: every *.json file in PRED_DIR that has the Qwen detection format, i.e.
    {
      "dataset_id": ...,
      "turns": [
        {
          "turn_id": ..., "speaker": ..., "text": ...,
          "matched": [ {predicted_resolution, ground_truth_resolution, ...}, ...],
          "false_positive_predictions": [ {ambiguous_phrase, resolved_entity}, ...],
          "missed_ground_truth": [ {ambiguous_phrase, ground_truth_resolution}, ...],
          "all_qwen_predictions": [ ... ]
        }, ...
      ]
    }

Detection (no threshold):
  TP  = ground-truth ambiguous phrase that Qwen detected   ("matched")
  FN  = ground-truth ambiguous phrase that Qwen missed      ("missed_ground_truth")
  FP  = phrase Qwen flagged that is not in the ground truth ("false_positive_predictions")
  TPR = TP / (TP + FN)

  FPR (turn level, classical FP / (FP + TN)):
        a turn with NO ground-truth ambiguity is a negative;
        FP turn = negative turn where Qwen still predicted >= 1 ambiguity
        TN turn = negative turn where Qwen predicted nothing
  (A phrase-level classical FPR is undefined because there is no finite set
   of negative phrases, so we also report the phrase-level false discovery
   rate FP / (TP + FP) and false positives per turn.)

Resolution quality, for every DETECTED phrase (we have its ground truth):
  predicted_resolution vs ground_truth_resolution, scored with the SAME
  metrics as the single-turn script:
  - semantic_similarity = cosine similarity of Sentence-BERT embeddings
  - sentence_similarity = ROUGE-L F1 (lexical overlap)
  reported as median (plus mean / std / n). No threshold is applied.

Results are reported per file, pooled over all files (micro) and as the
mean of the per-file values (macro).

Dependencies (install once):
    pip install sentence-transformers rouge-score numpy

Usage:
    python qwen_detection_similarity_tpr_fpr.py
    python qwen_detection_similarity_tpr_fpr.py --pred_dir "D:\\other\\folder"
"""

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from sentence_transformers import SentenceTransformer
from rouge_score import rouge_scorer


# =========================
# CONFIG  (change these, or override them on the command line)
# =========================
PRED_DIR = r"/lustre/nvwulf/scratch/ambasu/lexicon-framework/baselines/qwen_3_27b_fewshot_thinking_detection_predictions"
FILE_GLOB = "*.json"

# Output files (default: written inside PRED_DIR)
OUT_JSON_NAME = "qwen_detection_similarity_tpr_fpr_report.json"
OUT_CSV_NAME = "qwen_detection_similarity_tpr_fpr_per_file.csv"

# Same embedding model as the single-turn similarity script
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Files in PRED_DIR that are outputs of these scripts, not inputs
OWN_OUTPUTS = {OUT_JSON_NAME, "qwen_detection_compute_report.json"}


# =========================
# IO
# =========================
def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def is_detection_file(data: Any) -> bool:
    return isinstance(data, dict) and isinstance(data.get("turns"), list)


# =========================
# Text cleaning (identical to the single-turn script)
# =========================
def clean_text(s: Any) -> str:
    if not isinstance(s, str):
        return ""
    s = s.strip()
    s = s.strip('"').strip("'").strip("`").strip()
    s = re.sub(r"\s+", " ", s)
    return s


# =========================
# Metrics
# =========================
def semantic_similarities(model: SentenceTransformer, preds: List[str], gts: List[str]) -> np.ndarray:
    if not preds:
        return np.array([], dtype=float)
    emb_pred = model.encode(preds, convert_to_tensor=True, normalize_embeddings=True, show_progress_bar=False)
    emb_gt = model.encode(gts, convert_to_tensor=True, normalize_embeddings=True, show_progress_bar=False)
    # Row-wise cosine (avoids building an N x N matrix)
    out = (emb_pred * emb_gt).sum(dim=1).cpu().numpy().astype(float)
    # An empty prediction or ground truth gets 0, as in the ROUGE function
    for i, (p, g) in enumerate(zip(preds, gts)):
        if not p or not g:
            out[i] = 0.0
    return out


def rouge_l_f1_scores(scorer: rouge_scorer.RougeScorer, preds: List[str], gts: List[str]) -> np.ndarray:
    out = []
    for p, g in zip(preds, gts):
        if not p or not g:
            out.append(0.0)
            continue
        out.append(scorer.score(g, p)["rougeL"].fmeasure)  # (target, prediction)
    return np.array(out, dtype=float)


def aggregate(arr: np.ndarray) -> Dict[str, float]:
    if arr.size == 0:
        return {"n": 0, "median": float("nan"), "mean": float("nan"), "std": float("nan")}
    return {
        "n": int(arr.size),
        "median": float(np.median(arr)),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=0)),  # population std; switch to ddof=1 for sample std
    }


def safe_div(a: float, b: float) -> Optional[float]:
    return float(a) / float(b) if b else None


def f1(p: Optional[float], r: Optional[float]) -> Optional[float]:
    if p is None or r is None or (p + r) == 0:
        return None
    return 2 * p * r / (p + r)


# =========================
# Rates from raw counts
# =========================
COUNT_KEYS = [
    "turns", "ground_truth_ambiguities", "predicted_ambiguities",
    "true_positives", "false_negatives", "false_positives",
    "negative_turns", "fp_turns", "tn_turns",
]


def rates_from_counts(c: Dict[str, int]) -> Dict[str, Optional[float]]:
    tpr = safe_div(c["true_positives"], c["true_positives"] + c["false_negatives"])
    precision = safe_div(c["true_positives"], c["predicted_ambiguities"])
    return {
        "TPR": tpr,
        "precision": precision,
        "F1": f1(precision, tpr),
        "FPR_turn_level": safe_div(c["fp_turns"], c["negative_turns"]),
        "TNR_turn_level": safe_div(c["tn_turns"], c["negative_turns"]),
        "false_discovery_rate_phrase_level": safe_div(c["false_positives"], c["predicted_ambiguities"]),
        "false_positives_per_turn": safe_div(c["false_positives"], c["turns"]),
    }


# =========================
# Per-file processing
# =========================
def process_file(fp: Path, data: Dict[str, Any], model, scorer) -> Dict[str, Any]:
    turns = data.get("turns", []) or []

    pair_records: List[Dict[str, Any]] = []
    preds: List[str] = []
    gts: List[str] = []

    gt_total = pred_total = missed_total = fp_phrases = 0
    neg_turns = fp_turns = tn_turns = 0

    for t in turns:
        matched = t.get("matched", []) or []
        fps = t.get("false_positive_predictions", []) or []
        missed = t.get("missed_ground_truth", []) or []
        all_preds = t.get("all_qwen_predictions")
        n_pred = len(all_preds) if isinstance(all_preds, list) else len(matched) + len(fps)
        n_gt = len(matched) + len(missed)

        gt_total += n_gt
        pred_total += n_pred
        missed_total += len(missed)
        fp_phrases += len(fps)

        if n_gt == 0:
            neg_turns += 1
            if n_pred > 0:
                fp_turns += 1
            else:
                tn_turns += 1

        # Every detected ambiguous phrase has a ground truth -> score its resolution
        for m in matched:
            p = clean_text(m.get("predicted_resolution", ""))
            g = clean_text(m.get("ground_truth_resolution", ""))
            preds.append(p)
            gts.append(g)
            pair_records.append({
                "turn_id": t.get("turn_id"),
                "speaker": t.get("speaker"),
                "predicted_ambiguous_phrase": m.get("predicted_ambiguous_phrase"),
                "ground_truth_ambiguous_phrase": m.get("ground_truth_ambiguous_phrase"),
                "predicted_resolution": p,
                "ground_truth_resolution": g,
            })

    sem = semantic_similarities(model, preds, gts)
    rouge = rouge_l_f1_scores(scorer, preds, gts)

    for rec, s, r in zip(pair_records, sem, rouge):
        rec["semantic_similarity"] = float(s)
        rec["sentence_similarity_rougeL_f1"] = float(r)

    counts = {
        "turns": len(turns),
        "ground_truth_ambiguities": gt_total,
        "predicted_ambiguities": pred_total,
        "true_positives": len(pair_records),
        "false_negatives": missed_total,
        "false_positives": fp_phrases,
        "negative_turns": neg_turns,
        "fp_turns": fp_turns,
        "tn_turns": tn_turns,
    }

    return {
        "file": fp.name,
        "dataset_id": data.get("dataset_id"),
        "counts": counts,
        "rates": rates_from_counts(counts),
        "semantic_similarity_detected": aggregate(sem),
        "sentence_similarity_rougeL_f1_detected": aggregate(rouge),
        "pairs": pair_records,
        "_sem": sem,
        "_rouge": rouge,
    }


# =========================
# Main
# =========================
def fmt(x: Optional[float]) -> str:
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.4f}"


def main() -> Dict[str, Any]:
    ap = argparse.ArgumentParser(description="Sentence similarity + TPR/FPR for Qwen detection predictions.")
    ap.add_argument("--pred_dir", default=PRED_DIR, help="Folder with the Qwen detection JSON files")
    ap.add_argument("--glob", default=FILE_GLOB, help="File pattern inside pred_dir (default *.json)")
    ap.add_argument("--out_json", default=None, help="Report path (default: inside pred_dir)")
    ap.add_argument("--out_csv", default=None, help="Per-file CSV path (default: inside pred_dir)")
    ap.add_argument("--model", default=EMBED_MODEL_NAME, help="Sentence-BERT model name")
    args = ap.parse_args()

    pred_dir = Path(args.pred_dir)
    if not pred_dir.exists():
        raise RuntimeError(f"pred_dir does not exist: {pred_dir}")
    out_json = Path(args.out_json) if args.out_json else pred_dir / OUT_JSON_NAME
    out_csv = Path(args.out_csv) if args.out_csv else pred_dir / OUT_CSV_NAME

    skip_names = OWN_OUTPUTS | {out_json.name}
    files = sorted(p for p in pred_dir.glob(args.glob) if p.name not in skip_names)
    if not files:
        raise RuntimeError(f"No files matching {args.glob} in {pred_dir}")

    print(f"Loading embedding model: {args.model}")
    model = SentenceTransformer(args.model)
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)

    per_file: List[Dict[str, Any]] = []
    skipped: List[str] = []
    for fp in files:
        try:
            data = load_json(fp)
        except Exception as e:
            print(f"  [skip] {fp.name}: cannot read JSON ({e})")
            skipped.append(fp.name)
            continue
        if not is_detection_file(data):
            print(f"  [skip] {fp.name}: no 'turns' list (not a detection file)")
            skipped.append(fp.name)
            continue
        print(f"  scoring {fp.name}")
        per_file.append(process_file(fp, data, model, scorer))

    if not per_file:
        raise RuntimeError("No valid detection files were found.")

    # ---- Micro (pooled over all files) ----
    pooled = {k: sum(r["counts"][k] for r in per_file) for k in COUNT_KEYS}
    all_sem = np.concatenate([r["_sem"] for r in per_file])
    all_rouge = np.concatenate([r["_rouge"] for r in per_file])

    # ---- Macro (mean of per-file values) ----
    rate_keys = list(per_file[0]["rates"].keys())
    macro: Dict[str, Optional[float]] = {}
    for k in rate_keys:
        vals = [r["rates"][k] for r in per_file if r["rates"][k] is not None]
        macro[k] = float(np.mean(vals)) if vals else None
    for key, name in (("semantic_similarity_detected", "median_semantic_similarity"),
                      ("sentence_similarity_rougeL_f1_detected", "median_sentence_similarity_rougeL_f1")):
        vals = [r[key]["median"] for r in per_file if r[key]["n"] > 0]
        macro[name] = float(np.mean(vals)) if vals else None

    for r in per_file:
        r.pop("_sem")
        r.pop("_rouge")

    report = {
        "pred_dir": str(pred_dir),
        "embedding_model": args.model,
        "definitions": {
            "TP": "Ground-truth ambiguous phrase detected by Qwen (no similarity threshold).",
            "FN": "Ground-truth ambiguous phrase missed by Qwen.",
            "FP": "Phrase flagged by Qwen that is not a ground-truth ambiguity.",
            "TPR": "TP / (TP + FN).",
            "FPR_turn_level": "Turns with no ground-truth ambiguity are negatives. FPR = negative turns where Qwen predicted >=1 ambiguity / all negative turns.",
            "false_discovery_rate_phrase_level": "FP / all predicted phrases.",
            "semantic_similarity": "Cosine similarity of Sentence-BERT embeddings (predicted_resolution vs ground_truth_resolution), detected phrases only.",
            "sentence_similarity_rougeL_f1": "ROUGE-L F1 (lexical overlap), detected phrases only.",
        },
        "num_files": len(per_file),
        "skipped_files": skipped,
        "overall_micro": {
            "counts": pooled,
            "rates": rates_from_counts(pooled),
            "semantic_similarity_detected": aggregate(all_sem),
            "sentence_similarity_rougeL_f1_detected": aggregate(all_rouge),
        },
        "overall_macro_mean_of_files": macro,
        "per_file": per_file,
    }
    save_json(out_json, report)

    # ---- Per-file CSV ----
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file"] + COUNT_KEYS + rate_keys + [
            "median_semantic_sim", "mean_semantic_sim", "std_semantic_sim",
            "median_sentence_sim_rougeL", "mean_sentence_sim_rougeL", "std_sentence_sim_rougeL"])
        rows = [(r["file"], r["counts"], r["rates"], r["semantic_similarity_detected"],
                 r["sentence_similarity_rougeL_f1_detected"]) for r in per_file]
        rows.append(("ALL (micro)", pooled, report["overall_micro"]["rates"],
                     report["overall_micro"]["semantic_similarity_detected"],
                     report["overall_micro"]["sentence_similarity_rougeL_f1_detected"]))
        for name, c, rt, s, rg in rows:
            w.writerow([name] + [c[k] for k in COUNT_KEYS] + [rt[k] for k in rate_keys] + [
                s["median"], s["mean"], s["std"], rg["median"], rg["mean"], rg["std"]])

    # ---- Summary ----
    m = report["overall_micro"]
    c, rt = m["counts"], m["rates"]
    sem_a, rg_a = m["semantic_similarity_detected"], m["sentence_similarity_rougeL_f1_detected"]
    print("\n================ SUMMARY (all files pooled) ================")
    print(f"  files: {len(per_file)}   turns: {c['turns']}")
    print(f"  GT ambiguities: {c['ground_truth_ambiguities']}   predicted: {c['predicted_ambiguities']}")
    print(f"  TP (detected): {c['true_positives']}   FN (missed): {c['false_negatives']}   "
          f"FP phrases: {c['false_positives']}")
    print(f"  TPR                 : {fmt(rt['TPR'])}")
    print(f"  FPR (turn level)    : {fmt(rt['FPR_turn_level'])}   (FP turns={c['fp_turns']}, TN turns={c['tn_turns']})")
    print(f"  Precision / F1      : {fmt(rt['precision'])} / {fmt(rt['F1'])}")
    print(f"  False discovery rate: {fmt(rt['false_discovery_rate_phrase_level'])}   "
          f"FP per turn: {fmt(rt['false_positives_per_turn'])}")
    print(f"\n  Resolution similarity over the {sem_a['n']} detected phrases:")
    print(f"  Semantic similarity (SBERT): median={fmt(sem_a['median'])}  mean={fmt(sem_a['mean'])}  std={fmt(sem_a['std'])}")
    print(f"  Sentence similarity (RougeL): median={fmt(rg_a['median'])}  mean={fmt(rg_a['mean'])}  std={fmt(rg_a['std'])}")

    print("\n---------------- per file ----------------")
    for r in per_file:
        rr = r["rates"]
        print(f"  {r['file']}: TPR={fmt(rr['TPR'])}  FPR_turn={fmt(rr['FPR_turn_level'])}  "
              f"median_sem={fmt(r['semantic_similarity_detected']['median'])}  "
              f"median_rougeL={fmt(r['sentence_similarity_rougeL_f1_detected']['median'])}")

    print(f"\nFull report : {out_json}\nPer-file CSV: {out_csv}")
    return report


if __name__ == "__main__":
    main()