"""
Evaluate a local Qwen model (via Ollama) on Lexicon ground-truth resolution.

What this script does
---------------------
1. Reads every JSON dataset under DATASETS_DIR.
2. Groups ground_truth_resolutions by trigger_turn_id.
3. For each trigger turn, sends Qwen:
      - conversation transcript up to and including that turn
      - the complete mobile_context_snapshot
      - the ambiguous phrase(s) at that turn
   IMPORTANT: the true resolved_entity is NEVER included in the Qwen prompt.
4. Saves Qwen predictions to PRED_DIR.
5. Scores predicted_resolved_entity vs ground-truth resolved_entity using
   Qwen3 embeddings from Ollama + cosine similarity.
6. Records per-turn latency and Ollama compute/usage metrics.
7. Reports:
      - median per-turn latency for every conversation/file
      - median latency across all turns in all files
      - median of the per-file median latencies
      - similarity statistics and thresholded semantic accuracy
      - token/compute statistics

Requirements
------------
pip install requests numpy

Ollama must be running locally. Example:
    ollama serve

Make sure the Qwen model configured in QWEN_MODEL is installed:
    ollama list
"""

import json
import math
import re
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import requests


# ============================================================
# CONFIG
# ============================================================

DATASETS_DIR = Path(
    r"C:\Users\amart\Desktop\PhD projects\lexicon-framework"
    r"\data_generation\event_keywords\generated_datasets"
)

PRED_DIR = Path(
    r"C:\Users\amart\Desktop\PhD projects\lexicon-framework"
    r"\baselines\qwen_predictions"
)

# Kept inside qwen_predictions so predictions + evaluation live together.
OUT_FILE = PRED_DIR / "eval_report.json"

OLLAMA_URL = "http://localhost:11434/api/chat"
OLLAMA_EMBED_URL = "http://localhost:11434/api/embed"

# Change this if `ollama list` shows a different installed tag.
QWEN_MODEL = "qwen3:4b"

# Sentence similarity model. It runs on CPU if CUDA is unavailable.
SIMILARITY_MODEL = "qwen3-embedding:0.6b"

# Semantic "correctness" threshold. Raw cosine similarity is also always saved.
SIMILARITY_THRESHOLD = 0.80

# Reproducible / short resolution outputs.
TEMPERATURE = 0.0
SEED = 42
NUM_PREDICT = 256

# Qwen3 supports non-thinking mode. This reduces latency/compute and keeps
# the returned JSON clean.
THINK = False

# Keep model loaded between turns so first-load time does not dominate.
KEEP_ALIVE = "30m"

# None = use all transcript turns up through trigger_turn_id.
# Set e.g. 15 if you later want a cheaper context-window ablation.
MAX_HISTORY_TURNS: Optional[int] = None

# Network timeout for a single local Ollama request.
REQUEST_TIMEOUT_S = 600

# Set True to avoid re-running files whose prediction JSON already exists.
# The aggregate report will load those saved predictions.
RESUME_FROM_EXISTING = False


# ============================================================
# HELPERS
# ============================================================

def ns_to_s(value: Any) -> float:
    """Ollama durations are nanoseconds."""
    try:
        return float(value or 0) / 1_000_000_000.0
    except (TypeError, ValueError):
        return 0.0


def safe_div(a: float, b: float) -> float:
    return float(a / b) if b else 0.0


def safe_mean(values: List[float]) -> Optional[float]:
    return float(statistics.mean(values)) if values else None


def safe_median(values: List[float]) -> Optional[float]:
    return float(statistics.median(values)) if values else None


def safe_stdev(values: List[float]) -> Optional[float]:
    return float(statistics.stdev(values)) if len(values) >= 2 else None


def normalize_text(text: Any) -> str:
    """
    Conservative normalization for exact-match reporting.
    Semantic scoring is still done independently with embeddings.
    """
    text = str(text or "").strip().lower()
    text = re.sub(r"\s+", " ", text)
    text = text.strip(" \t\r\n.,;:!?\"'")
    return text


def find_turn(transcript: List[Dict[str, Any]], turn_id: int) -> Dict[str, Any]:
    for turn in transcript:
        if int(turn.get("turn_id", -1)) == int(turn_id):
            return turn
    raise KeyError(f"turn_id={turn_id} not found in conversation_transcript")


def transcript_until(
    transcript: List[Dict[str, Any]],
    trigger_turn_id: int,
    max_history_turns: Optional[int] = None,
) -> List[Dict[str, Any]]:
    turns = [
        t for t in transcript
        if int(t.get("turn_id", -1)) <= int(trigger_turn_id)
    ]
    turns.sort(key=lambda x: int(x.get("turn_id", 0)))

    if max_history_turns is not None and max_history_turns > 0:
        turns = turns[-max_history_turns:]

    return turns


def format_transcript(turns: List[Dict[str, Any]]) -> str:
    lines = []
    for turn in turns:
        tid = turn.get("turn_id")
        speaker = turn.get("speaker", "Unknown")
        text = turn.get("text", "")
        lines.append(f"[Turn {tid}] {speaker}: {text}")
    return "\n".join(lines)


def group_gt_by_turn(
    ground_truth: List[Dict[str, Any]]
) -> Dict[int, List[Dict[str, Any]]]:
    grouped: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for idx, item in enumerate(ground_truth):
        copied = dict(item)
        # Unique id protects against the same ambiguous phrase appearing twice
        # in one turn with different referents.
        copied["_item_id"] = idx
        grouped[int(item["trigger_turn_id"])].append(copied)
    return dict(sorted(grouped.items()))


def json_schema_for_resolution() -> Dict[str, Any]:
    """
    Ollama supports structured output via a JSON schema.
    """
    return {
        "type": "object",
        "properties": {
            "resolutions": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "item_id": {"type": "integer"},
                        "ambiguous_phrase": {"type": "string"},
                        "resolved_entity": {"type": "string"},
                    },
                    "required": [
                        "item_id",
                        "ambiguous_phrase",
                        "resolved_entity",
                    ],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["resolutions"],
        "additionalProperties": False,
    }


def build_messages(
    transcript: List[Dict[str, Any]],
    mobile_context_snapshot: Dict[str, Any],
    trigger_turn_id: int,
    gt_items_for_turn: List[Dict[str, Any]],
) -> List[Dict[str, str]]:
    """
    Build a leakage-free prompt.

    The prompt includes ambiguous phrases but NEVER true resolved_entity values.
    """
    current_turn = find_turn(transcript, trigger_turn_id)
    history = transcript_until(
        transcript,
        trigger_turn_id,
        max_history_turns=MAX_HISTORY_TURNS,
    )

    phrase_items = [
        {
            "item_id": int(item["_item_id"]),
            "ambiguous_phrase": str(item.get("ambiguous_phrase", "")),
        }
        for item in gt_items_for_turn
    ]

    system = (
        "You are an entity/reference resolution system for a dialogue dataset. "
        "Resolve each ambiguous phrase using ONLY: "
        "(1) the conversation transcript up to and including the target turn, "
        "and (2) the supplied mobile_context_snapshot. "
        "Do not assume access to ground truth or hidden metadata. "
        "Use dialogue coreference, speaker identity, temporal context, and "
        "mobile context when supported. "
        "Return the most specific entity supported by the evidence. "
        "Do not invent exact filenames, people, dates, locations, IDs, or facts "
        "that are absent from the supplied evidence. "
        "If the evidence supports only a generic entity, return that generic "
        "entity rather than hallucinating a more specific one. "
        "Return only the structured JSON requested by the schema."
    )

    user_payload = {
        "target_turn_id": trigger_turn_id,
        "target_speaker": current_turn.get("speaker"),
        "target_turn_text": current_turn.get("text"),
        "ambiguous_items": phrase_items,
        "mobile_context_snapshot": mobile_context_snapshot,
        "conversation_transcript_up_to_target": format_transcript(history),
    }

    return [
        {"role": "system", "content": system},
        {
            "role": "user",
            "content": json.dumps(user_payload, ensure_ascii=False, indent=2),
        },
    ]


def call_qwen(
    session: requests.Session,
    messages: List[Dict[str, str]],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Call local Ollama Qwen and return:
      parsed_output, metrics
    """
    payload = {
        "model": QWEN_MODEL,
        "messages": messages,
        "stream": False,
        "format": json_schema_for_resolution(),
        "think": THINK,
        "keep_alive": KEEP_ALIVE,
        "options": {
            "temperature": TEMPERATURE,
            "seed": SEED,
            "num_predict": NUM_PREDICT,
        },
    }

    wall_start = time.perf_counter()
    response = session.post(
        OLLAMA_URL,
        json=payload,
        timeout=REQUEST_TIMEOUT_S,
    )
    wall_latency_s = time.perf_counter() - wall_start

    response.raise_for_status()
    result = response.json()

    content = result.get("message", {}).get("content", "")
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError as exc:
        raise ValueError(
            "Qwen returned non-JSON content despite structured output.\n"
            f"Raw content:\n{content}"
        ) from exc

    total_s = ns_to_s(result.get("total_duration"))
    load_s = ns_to_s(result.get("load_duration"))
    prompt_eval_s = ns_to_s(result.get("prompt_eval_duration"))
    generation_s = ns_to_s(result.get("eval_duration"))

    prompt_tokens = int(result.get("prompt_eval_count") or 0)
    output_tokens = int(result.get("eval_count") or 0)

    metrics = {
        # End-to-end time measured by Python around the HTTP call.
        "wall_latency_s": wall_latency_s,

        # Ollama's internal timing metrics.
        "ollama_total_s": total_s,
        "model_load_s": load_s,
        "prompt_eval_s": prompt_eval_s,
        "generation_s": generation_s,

        # Compute / usage proxies reported by Ollama.
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "total_tokens": prompt_tokens + output_tokens,
        "prompt_tokens_per_s": safe_div(prompt_tokens, prompt_eval_s),
        "generation_tokens_per_s": safe_div(output_tokens, generation_s),

        "done_reason": result.get("done_reason"),
    }

    return parsed, metrics


def warm_up_qwen(session: requests.Session) -> None:
    """
    Warm-up is excluded from evaluation latency.
    It helps avoid making the first evaluated turn mostly a model-load benchmark.
    """
    payload = {
        "model": QWEN_MODEL,
        "messages": [{"role": "user", "content": 'Reply exactly as JSON: {"ok": true}'}],
        "stream": False,
        "format": "json",
        "think": False,
        "keep_alive": KEEP_ALIVE,
        "options": {
            "temperature": 0,
            "num_predict": 16,
            "seed": SEED,
        },
    }
    response = session.post(
        OLLAMA_URL,
        json=payload,
        timeout=REQUEST_TIMEOUT_S,
    )

    if not response.ok:
        try:
            detail = response.json()
        except Exception:
            detail = response.text

        raise RuntimeError(
            f"Ollama warm-up failed.\n"
            f"URL: {OLLAMA_URL}\n"
            f"Model: {QWEN_MODEL}\n"
            f"HTTP status: {response.status_code}\n"
            f"Ollama response: {detail}\n\n"
            f"Check `ollama list` and make sure QWEN_MODEL exactly matches "
            f"an installed model tag."
        )


def check_ollama(session: requests.Session) -> None:
    """
    Give a useful error before processing the dataset.
    """
    base = OLLAMA_URL.rsplit("/api/", 1)[0]
    try:
        response = session.get(f"{base}/api/tags", timeout=15)
        response.raise_for_status()
        tags = response.json().get("models", [])
        names = {m.get("name") for m in tags}

        missing = []

        if QWEN_MODEL not in names:
            missing.append(
                f"generation model {QWEN_MODEL!r}"
            )

        if SIMILARITY_MODEL not in names:
            missing.append(
                f"embedding model {SIMILARITY_MODEL!r}"
            )

        if missing:
            print("\nInstalled Ollama models:")
            for name in sorted(n for n in names if n):
                print(f"  - {name}")

        if QWEN_MODEL not in names:
            installed_text = "\n".join(
                f"    - {name}" for name in sorted(n for n in names if n)
            ) or "    (no installed models reported)"
            raise RuntimeError(
                f"Configured Qwen model {QWEN_MODEL!r} is not installed in Ollama.\n\n"
                f"Installed models:\n{installed_text}\n\n"
                f"Either install it with:\n"
                f"    ollama pull {QWEN_MODEL}\n\n"
                f"or set QWEN_MODEL near the top of this script to the exact "
                f"name shown by `ollama list`."
            )

        if SIMILARITY_MODEL not in names:
            raise RuntimeError(
                f"Embedding model {SIMILARITY_MODEL!r} is not installed.\n"
                f"Run this once in PowerShell:\n\n"
                f"    ollama pull {SIMILARITY_MODEL}\n\n"
                f"Then run this script again."
            )
    except requests.RequestException as exc:
        raise RuntimeError(
            "Cannot reach local Ollama at http://localhost:11434.\n"
            "Start Ollama (for example `ollama serve`) and run again."
        ) from exc


def build_prediction_map(parsed: Dict[str, Any]) -> Dict[int, Dict[str, Any]]:
    pred_map: Dict[int, Dict[str, Any]] = {}
    for item in parsed.get("resolutions", []):
        try:
            pred_map[int(item["item_id"])] = item
        except (KeyError, TypeError, ValueError):
            continue
    return pred_map


def embed_similarity_batch(
    session: requests.Session,
    prediction_pairs: List[Tuple[str, str]],
) -> List[float]:
    """
    Compute cosine similarity using a local Ollama embedding model.

    This avoids sentence-transformers / PyTorch entirely.
    Both predictions and references are embedded in one batched request.
    """
    if not prediction_pairs:
        return []

    # Interleave prediction and ground truth:
    # [pred0, gt0, pred1, gt1, ...]
    inputs: List[str] = []
    for pred, gt in prediction_pairs:
        inputs.append(str(pred or ""))
        inputs.append(str(gt or ""))

    payload = {
        "model": SIMILARITY_MODEL,
        "input": inputs,
        "keep_alive": KEEP_ALIVE,
    }

    response = session.post(
        OLLAMA_EMBED_URL,
        json=payload,
        timeout=REQUEST_TIMEOUT_S,
    )
    response.raise_for_status()
    result = response.json()

    embeddings = result.get("embeddings", [])
    expected = len(inputs)

    if len(embeddings) != expected:
        raise ValueError(
            f"Ollama embedding model returned {len(embeddings)} embeddings; "
            f"expected {expected}."
        )

    similarities: List[float] = []

    for i in range(0, len(embeddings), 2):
        a = np.asarray(embeddings[i], dtype=np.float64)
        b = np.asarray(embeddings[i + 1], dtype=np.float64)

        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        if denom == 0.0:
            sim = 0.0
        else:
            sim = float(np.dot(a, b) / denom)

        # Numerical safety.
        sim = max(-1.0, min(1.0, sim))
        similarities.append(sim)

    return similarities

def prediction_output_path(source_file: Path) -> Path:
    """
    Preserve any subdirectory structure under DATASETS_DIR to avoid collisions.
    """
    relative = source_file.relative_to(DATASETS_DIR)
    out = PRED_DIR / relative
    return out.with_name(out.stem + ".qwen_predictions.json")


def summarize_file(file_result: Dict[str, Any]) -> Dict[str, Any]:
    turns = file_result.get("turn_predictions", [])

    wall = [
        float(t["compute"]["wall_latency_s"])
        for t in turns
        if t.get("compute", {}).get("wall_latency_s") is not None
    ]
    ollama_total = [
        float(t["compute"]["ollama_total_s"])
        for t in turns
        if t.get("compute", {}).get("ollama_total_s") is not None
    ]
    prompt_eval = [
        float(t["compute"]["prompt_eval_s"])
        for t in turns
        if t.get("compute", {}).get("prompt_eval_s") is not None
    ]
    generation = [
        float(t["compute"]["generation_s"])
        for t in turns
        if t.get("compute", {}).get("generation_s") is not None
    ]
    gen_tps = [
        float(t["compute"]["generation_tokens_per_s"])
        for t in turns
        if t.get("compute", {}).get("generation_tokens_per_s") is not None
    ]

    resolution_rows = [
        r
        for t in turns
        for r in t.get("resolutions", [])
        if r.get("sentence_similarity") is not None
    ]
    similarities = [float(r["sentence_similarity"]) for r in resolution_rows]

    correct_semantic = [
        bool(r.get("semantic_correct_at_threshold"))
        for r in resolution_rows
    ]
    exact = [bool(r.get("exact_match")) for r in resolution_rows]

    return {
        "n_turn_calls": len(turns),
        "n_resolutions": len(resolution_rows),

        "median_turn_wall_latency_s": safe_median(wall),
        "mean_turn_wall_latency_s": safe_mean(wall),
        "std_turn_wall_latency_s": safe_stdev(wall),

        "median_turn_ollama_total_s": safe_median(ollama_total),
        "median_prompt_eval_s": safe_median(prompt_eval),
        "median_generation_s": safe_median(generation),
        "median_generation_tokens_per_s": safe_median(gen_tps),

        "mean_sentence_similarity": safe_mean(similarities),
        "median_sentence_similarity": safe_median(similarities),
        "min_sentence_similarity": min(similarities) if similarities else None,
        "max_sentence_similarity": max(similarities) if similarities else None,

        "semantic_accuracy_at_threshold": (
            safe_mean([1.0 if x else 0.0 for x in correct_semantic])
            if correct_semantic else None
        ),
        "exact_match_accuracy": (
            safe_mean([1.0 if x else 0.0 for x in exact])
            if exact else None
        ),

        "total_prompt_tokens": sum(
            int(t.get("compute", {}).get("prompt_tokens", 0))
            for t in turns
        ),
        "total_output_tokens": sum(
            int(t.get("compute", {}).get("output_tokens", 0))
            for t in turns
        ),
    }


def process_file(
    source_file: Path,
    session: requests.Session,
) -> Dict[str, Any]:
    with source_file.open("r", encoding="utf-8") as f:
        data = json.load(f)

    transcript = data.get("conversation_transcript", [])
    mobile_snapshot = data.get("mobile_context_snapshot", {})
    gt_list = data.get("ground_truth_resolutions", [])

    if not transcript:
        raise ValueError("Missing or empty conversation_transcript")
    if not gt_list:
        raise ValueError("Missing or empty ground_truth_resolutions")

    grouped = group_gt_by_turn(gt_list)
    turn_predictions: List[Dict[str, Any]] = []

    for turn_index, (trigger_turn_id, gt_items) in enumerate(grouped.items(), start=1):
        current_turn = find_turn(transcript, trigger_turn_id)
        messages = build_messages(
            transcript=transcript,
            mobile_context_snapshot=mobile_snapshot,
            trigger_turn_id=trigger_turn_id,
            gt_items_for_turn=gt_items,
        )

        parsed, compute = call_qwen(session, messages)
        pred_map = build_prediction_map(parsed)

        pairs: List[Tuple[str, str]] = []
        raw_rows: List[Dict[str, Any]] = []

        for gt_item in gt_items:
            item_id = int(gt_item["_item_id"])
            pred_item = pred_map.get(item_id, {})

            predicted = str(pred_item.get("resolved_entity", "")).strip()
            ground_truth = str(gt_item.get("resolved_entity", "")).strip()

            raw_rows.append({
                "item_id": item_id,
                "ambiguous_phrase": gt_item.get("ambiguous_phrase"),
                "predicted_resolved_entity": predicted,
                "ground_truth_resolved_entity": ground_truth,
                "resolution_source": gt_item.get("resolution_source"),
            })
            pairs.append((predicted, ground_truth))

        similarities = embed_similarity_batch(session, pairs)

        scored_rows: List[Dict[str, Any]] = []
        for row, sim in zip(raw_rows, similarities):
            exact_match = (
                normalize_text(row["predicted_resolved_entity"])
                == normalize_text(row["ground_truth_resolved_entity"])
            )

            row["sentence_similarity"] = sim
            row["semantic_correct_at_threshold"] = bool(
                sim >= SIMILARITY_THRESHOLD
            )
            row["exact_match"] = exact_match
            scored_rows.append(row)

        turn_predictions.append({
            "trigger_turn_id": trigger_turn_id,
            "speaker": current_turn.get("speaker"),
            "turn_text": current_turn.get("text"),
            "n_ambiguous_phrases": len(gt_items),
            "compute": compute,
            "resolutions": scored_rows,
        })

        print(
            f"    turn {trigger_turn_id:>3} "
            f"({turn_index}/{len(grouped)}): "
            f"{compute['wall_latency_s']:.3f}s, "
            f"{compute['prompt_tokens']} in / "
            f"{compute['output_tokens']} out"
        )

    result = {
        "dataset_id": data.get("dataset_id"),
        "source_file": str(source_file),
        "model": QWEN_MODEL,
        "sentence_similarity_model": SIMILARITY_MODEL,
        "similarity_threshold": SIMILARITY_THRESHOLD,
        "evaluation_design": {
            "qwen_input": [
                "conversation_transcript up to and including trigger turn",
                "mobile_context_snapshot",
                "ambiguous phrase(s) for that trigger turn",
            ],
            "ground_truth_leakage": False,
            "ground_truth_used_only_after_inference_for_scoring": True,
            "max_history_turns": MAX_HISTORY_TURNS,
            "qwen_thinking_enabled": THINK,
        },
        "turn_predictions": turn_predictions,
    }

    result["summary"] = summarize_file(result)
    return result


def aggregate_results(file_results: List[Dict[str, Any]]) -> Dict[str, Any]:
    per_file = []
    all_turns = []
    all_resolutions = []

    for result in file_results:
        summary = result.get("summary") or summarize_file(result)
        per_file.append({
            "dataset_id": result.get("dataset_id"),
            "source_file": result.get("source_file"),
            **summary,
        })

        turns = result.get("turn_predictions", [])
        all_turns.extend(turns)
        for turn in turns:
            all_resolutions.extend(turn.get("resolutions", []))

    wall = [
        float(t["compute"]["wall_latency_s"])
        for t in all_turns
        if t.get("compute", {}).get("wall_latency_s") is not None
    ]
    ollama_total = [
        float(t["compute"]["ollama_total_s"])
        for t in all_turns
        if t.get("compute", {}).get("ollama_total_s") is not None
    ]
    prompt_eval = [
        float(t["compute"]["prompt_eval_s"])
        for t in all_turns
        if t.get("compute", {}).get("prompt_eval_s") is not None
    ]
    generation = [
        float(t["compute"]["generation_s"])
        for t in all_turns
        if t.get("compute", {}).get("generation_s") is not None
    ]
    gen_tps = [
        float(t["compute"]["generation_tokens_per_s"])
        for t in all_turns
        if t.get("compute", {}).get("generation_tokens_per_s") is not None
    ]

    sims = [
        float(r["sentence_similarity"])
        for r in all_resolutions
        if r.get("sentence_similarity") is not None
    ]
    semantic_correct = [
        1.0 if r.get("semantic_correct_at_threshold") else 0.0
        for r in all_resolutions
        if r.get("sentence_similarity") is not None
    ]
    exact = [
        1.0 if r.get("exact_match") else 0.0
        for r in all_resolutions
        if r.get("sentence_similarity") is not None
    ]

    file_medians = [
        float(row["median_turn_wall_latency_s"])
        for row in per_file
        if row.get("median_turn_wall_latency_s") is not None
    ]

    overall = {
        "n_files": len(file_results),
        "n_turn_calls": len(all_turns),
        "n_resolutions": len(all_resolutions),

        # Requested latency aggregates:
        "median_turn_wall_latency_s_all_turns": safe_median(wall),
        "mean_turn_wall_latency_s_all_turns": safe_mean(wall),
        "std_turn_wall_latency_s_all_turns": safe_stdev(wall),

        # Also report the median of each conversation's median.
        "median_of_file_median_turn_wall_latency_s": safe_median(file_medians),

        "median_turn_ollama_total_s": safe_median(ollama_total),
        "median_prompt_eval_s": safe_median(prompt_eval),
        "median_generation_s": safe_median(generation),
        "median_generation_tokens_per_s": safe_median(gen_tps),

        "mean_sentence_similarity": safe_mean(sims),
        "median_sentence_similarity": safe_median(sims),
        "std_sentence_similarity": safe_stdev(sims),
        "min_sentence_similarity": min(sims) if sims else None,
        "max_sentence_similarity": max(sims) if sims else None,

        "semantic_accuracy_at_threshold": safe_mean(semantic_correct),
        "exact_match_accuracy": safe_mean(exact),

        "total_prompt_tokens": sum(
            int(t.get("compute", {}).get("prompt_tokens", 0))
            for t in all_turns
        ),
        "total_output_tokens": sum(
            int(t.get("compute", {}).get("output_tokens", 0))
            for t in all_turns
        ),
    }

    return {
        "config": {
            "datasets_dir": str(DATASETS_DIR),
            "prediction_dir": str(PRED_DIR),
            "out_file": str(OUT_FILE),
            "ollama_url": OLLAMA_URL,
            "qwen_model": QWEN_MODEL,
            "sentence_similarity_model": SIMILARITY_MODEL,
            "similarity_threshold": SIMILARITY_THRESHOLD,
            "temperature": TEMPERATURE,
            "seed": SEED,
            "num_predict": NUM_PREDICT,
            "think": THINK,
            "keep_alive": KEEP_ALIVE,
            "max_history_turns": MAX_HISTORY_TURNS,
            "warmup_excluded_from_evaluation": True,
        },
        "overall": overall,
        "per_file": per_file,
    }


def print_final_report(report: Dict[str, Any]) -> None:
    overall = report["overall"]

    print("\n" + "=" * 88)
    print("QWEN GROUND-TRUTH RESOLUTION EVALUATION")
    print("=" * 88)
    print(f"Files:                     {overall['n_files']}")
    print(f"Turn-level Qwen calls:     {overall['n_turn_calls']}")
    print(f"Resolved phrases scored:   {overall['n_resolutions']}")

    print("\nLATENCY")
    print("-" * 88)
    print(
        "Median per-turn latency across ALL turns: "
        f"{overall['median_turn_wall_latency_s_all_turns']:.4f} s"
        if overall["median_turn_wall_latency_s_all_turns"] is not None
        else "Median per-turn latency across ALL turns: N/A"
    )
    print(
        "Median of per-file median latencies:       "
        f"{overall['median_of_file_median_turn_wall_latency_s']:.4f} s"
        if overall["median_of_file_median_turn_wall_latency_s"] is not None
        else "Median of per-file median latencies: N/A"
    )

    print("\nPER-FILE MEDIAN TURN LATENCY")
    print("-" * 88)
    for row in report["per_file"]:
        med = row.get("median_turn_wall_latency_s")
        med_text = f"{med:.4f} s" if med is not None else "N/A"
        print(f"{Path(row['source_file']).name:<55} {med_text:>15}")

    print("\nSIMILARITY")
    print("-" * 88)
    if overall["mean_sentence_similarity"] is not None:
        print(
            f"Mean sentence similarity:                  "
            f"{overall['mean_sentence_similarity']:.4f}"
        )
        print(
            f"Median sentence similarity:                "
            f"{overall['median_sentence_similarity']:.4f}"
        )
        print(
            f"Semantic accuracy @ {SIMILARITY_THRESHOLD:.2f}:             "
            f"{100.0 * overall['semantic_accuracy_at_threshold']:.2f}%"
        )
        print(
            f"Exact normalized match accuracy:           "
            f"{100.0 * overall['exact_match_accuracy']:.2f}%"
        )

    print("\nCOMPUTE / USAGE")
    print("-" * 88)
    print(f"Total prompt tokens:                       {overall['total_prompt_tokens']}")
    print(f"Total output tokens:                       {overall['total_output_tokens']}")

    if overall["median_prompt_eval_s"] is not None:
        print(
            f"Median prompt evaluation time/turn:         "
            f"{overall['median_prompt_eval_s']:.4f} s"
        )
    if overall["median_generation_s"] is not None:
        print(
            f"Median generation time/turn:                "
            f"{overall['median_generation_s']:.4f} s"
        )
    if overall["median_generation_tokens_per_s"] is not None:
        print(
            f"Median generation speed:                    "
            f"{overall['median_generation_tokens_per_s']:.2f} tok/s"
        )

    print("\nSaved evaluation report:")
    print(OUT_FILE)
    print("=" * 88)


# ============================================================
# MAIN
# ============================================================

def main() -> None:
    if not DATASETS_DIR.exists():
        raise FileNotFoundError(
            f"DATASETS_DIR does not exist:\n{DATASETS_DIR}"
        )

    PRED_DIR.mkdir(parents=True, exist_ok=True)

    # Prevent the generated report/predictions from accidentally becoming inputs
    # if directories are ever reorganized.
    json_files = sorted(
        p for p in DATASETS_DIR.rglob("*.json")
        if "qwen_predictions" not in {part.lower() for part in p.parts}
    )

    if not json_files:
        raise FileNotFoundError(
            f"No JSON files found under:\n{DATASETS_DIR}"
        )

    print(f"Found {len(json_files)} JSON dataset file(s).")
    print(f"Qwen model: {QWEN_MODEL}")
    print(f"Similarity model: {SIMILARITY_MODEL}")
    print(f"Semantic correctness threshold: {SIMILARITY_THRESHOLD:.2f}")

    session = requests.Session()
    check_ollama(session)

    print("\nUsing Ollama embedding model for semantic similarity:")
    print(f"  {SIMILARITY_MODEL}")

    print("Warming up Qwen (warm-up is NOT counted in evaluation latency)...")
    warm_up_qwen(session)

    file_results: List[Dict[str, Any]] = []
    failures: List[Dict[str, str]] = []

    for file_idx, source_file in enumerate(json_files, start=1):
        print("\n" + "=" * 88)
        print(f"[{file_idx}/{len(json_files)}] {source_file}")
        print("=" * 88)

        out_path = prediction_output_path(source_file)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        if RESUME_FROM_EXISTING and out_path.exists():
            print(f"  Loading existing prediction: {out_path}")
            try:
                with out_path.open("r", encoding="utf-8") as f:
                    existing = json.load(f)
                if "summary" not in existing:
                    existing["summary"] = summarize_file(existing)
                file_results.append(existing)
                continue
            except Exception as exc:
                print(f"  Existing file could not be loaded; re-running. Error: {exc}")

        try:
            result = process_file(
                source_file=source_file,
                session=session,
            )
            file_results.append(result)

            with out_path.open("w", encoding="utf-8") as f:
                json.dump(result, f, indent=2, ensure_ascii=False)

            med = result["summary"]["median_turn_wall_latency_s"]
            sim = result["summary"]["median_sentence_similarity"]

            print(f"\n  Saved: {out_path}")
            if med is not None:
                print(f"  Median turn latency: {med:.4f} s")
            if sim is not None:
                print(f"  Median similarity:   {sim:.4f}")

        except Exception as exc:
            failure = {
                "source_file": str(source_file),
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
            failures.append(failure)
            print(f"  ERROR: {failure}")

        # Checkpoint aggregate report after every file.
        checkpoint = aggregate_results(file_results)
        checkpoint["failures"] = failures

        with OUT_FILE.open("w", encoding="utf-8") as f:
            json.dump(checkpoint, f, indent=2, ensure_ascii=False)

    final_report = aggregate_results(file_results)
    final_report["failures"] = failures

    with OUT_FILE.open("w", encoding="utf-8") as f:
        json.dump(final_report, f, indent=2, ensure_ascii=False)

    print_final_report(final_report)

    if failures:
        print("\nFAILED FILES")
        print("-" * 88)
        for failure in failures:
            print(f"{failure['source_file']}")
            print(f"  {failure['error_type']}: {failure['error']}")


if __name__ == "__main__":
    main()
