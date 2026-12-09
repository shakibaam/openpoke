"""Threshold calibration for agent_retrieval="dense_threshold" (offline, no LLM, real MiniLM).

CALIBRATION, not evaluation: it reuses the routing dataset (server/evals/routing/scenarios.json: 36 cases,
50- and 200-agent rosters). The end-to-end evaluation (evaluate.py) uses separate, newly written requests.

For every case: build the real query (current message + conversation), the real agent cards of every
agent, and the real cosine score of each card (the same DenseRanker the server uses). Then, for each
threshold, the shown list is "cards scoring >= threshold, best first, at most 5", exactly as in
select_agents, and we measure:
  - Recall@5 over cases whose answer uses an existing agent (keeping relevant agents),
  - shown agents per case and irrelevant ones among them (filtering irrelevant candidates),
  - empty list rate on "new" cases, where no existing agent fits.

Selection rule, fixed before looking at the numbers: the largest threshold whose pooled Recall@5 is as high
as top-5 without a threshold (no relevant agent may be lost to the threshold).

Run:
  python -m server.evals.lifecycle.calibrate
"""

from __future__ import annotations

import argparse
import json
import logging
import tempfile
from pathlib import Path
from typing import List

import numpy as np

from ...config import get_settings
from ...services.conversation import log as conversation_log_module
from ...services.execution import agent_retrieval, get_agent_roster
from ...services.execution.agent_cards import build_cards
from ...services.execution.agent_retrieval import build_query
from ...services.execution.summarization import forget_agent_working_memories
from ..routing.dataset import CLARIFY, NEW
from ..routing.evaluate import DATASET_PATH, _load_dense_model, _use_folder, _write_context, build_template, recall

THRESHOLDS = [round(t, 2) for t in np.arange(0.0, 0.71, 0.05)]
TOP_K = 5
SIZES = [50, 200]
RESULTS_DIR = Path(__file__).with_name("results")


def gold_agents(decisions: list) -> set:
    return {name for alt in decisions if alt != CLARIFY for slot in alt for name in slot if name != NEW}


def score_cases(data: dict, size: int, folder: Path) -> List[dict]:
    """Per case: every agent's cosine score for the case's real query."""
    build_template(data, size, folder)
    _use_folder(folder)
    ranker = agent_retrieval._dense_ranker
    cards = build_cards(get_agent_roster().get_agents(include_archived=True))
    rows = []
    for i, case in enumerate(data["cases"]):
        conversation_log_module._conversation_log = conversation_log_module.ConversationLog(folder / f"conversation_{i}.log")
        _write_context(case)
        scores = ranker.scores(build_query(case["request"]), cards)
        order = sorted(range(len(cards)), key=lambda j: -scores[j])
        rows.append({"size": size, "case_id": case["id"], "type": case["type"], "decisions": case["decisions"],
                     "ranked": [(cards[j].name, round(float(scores[j]), 4)) for j in order]})
    forget_agent_working_memories()
    return rows


def shown_at(row: dict, threshold) -> List[str]:
    ranked = row["ranked"] if threshold is None else [(n, s) for n, s in row["ranked"] if s >= threshold]
    return [name for name, _ in ranked[:TOP_K]]


def metrics_at(rows: List[dict], threshold) -> dict:
    recalls, shown_counts, irrelevant, new_empty, other = [], [], [], [], 0
    for row in rows:
        shown = shown_at(row, threshold)
        gold = gold_agents(row["decisions"])
        r = recall(row["decisions"], shown)["recall_at_k"]
        if r is not None:
            recalls.append(r)
        elif row["type"] != "new":
            other += 1
        shown_counts.append(len(shown))
        irrelevant.append(sum(name not in gold for name in shown))
        if row["type"] == "new":
            new_empty.append(not shown)
    mean = lambda v: round(sum(v) / len(v), 3) if v else None
    return {"threshold": threshold, "recall_at_5": mean(recalls), "reuse_cases": len(recalls),
            "cases_missing_a_relevant_agent": sum(r < 1 for r in recalls), "other_cases": other,
            "shown_mean": mean(shown_counts), "irrelevant_shown_mean": mean(irrelevant),
            "new_cases_empty_rate": mean(new_empty), "new_cases": len(new_empty)}


def score_distribution(rows: List[dict]) -> dict:
    """Best gold-agent score per reuse case vs best score on 'new' cases (where nothing should be shown)."""
    gold_best, new_best = [], []
    for row in rows:
        gold = gold_agents(row["decisions"])
        if row["type"] == "new":
            new_best.append(row["ranked"][0][1])
        elif gold:
            gold_best.append(max(s for n, s in row["ranked"] if n in gold))
    pct = lambda v, q: round(float(np.percentile(v, q)), 3) if v else None
    return {"gold_best_score": {"min": pct(gold_best, 0), "p10": pct(gold_best, 10), "median": pct(gold_best, 50)},
            "new_case_top_score": {"median": pct(new_best, 50), "max": pct(new_best, 100)}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=RESULTS_DIR / "calibration")
    args = parser.parse_args()
    logging.disable(logging.INFO)

    settings = get_settings()
    saved_threshold = settings.execution_summary_threshold
    settings.execution_summary_threshold = 0
    data = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    model_load_s = _load_dense_model()
    rows = []
    try:
        for size in SIZES:
            with tempfile.TemporaryDirectory() as tmp:
                rows += score_cases(data, size, Path(tmp))
    finally:
        settings.execution_summary_threshold = saved_threshold

    by_size = {str(size): [metrics_at([r for r in rows if r["size"] == size], t) for t in [None, *THRESHOLDS]]
               for size in SIZES}
    pooled = [metrics_at(rows, t) for t in [None, *THRESHOLDS]]
    baseline = pooled[0]["recall_at_5"]
    chosen = max(m["threshold"] for m in pooled[1:] if m["recall_at_5"] >= baseline)

    print(f"\nCalibration on the routing dataset ({len(data['cases'])} cases x rosters {SIZES}); "
          f"top-{TOP_K}; model load {model_load_s}s\n")
    p = pooled[0]
    print(f"Case instances: {len(data['cases'])} cases x {len(SIZES)} roster sizes = {len(rows)}: "
          f"{p['reuse_cases']} need an existing agent (Recall@5), {p['new_cases']} are 'new' (no agent fits), "
          f"{p['other_cases']} are neither (clarify-only, or only new agents in every valid answer)\n")
    header = "threshold | Recall@5 | cases missing a relevant agent | shown/case | irrelevant/case | empty on new cases"
    print(header)
    print("-" * len(header))
    for m in pooled:
        label = "none" if m["threshold"] is None else f"{m['threshold']:.2f}"
        mark = "  <- chosen" if m["threshold"] == chosen else ""
        print(f"{label:>9} | {m['recall_at_5']:.3f}    | {m['cases_missing_a_relevant_agent']:>30} | {m['shown_mean']:>10} | "
              f"{m['irrelevant_shown_mean']:>15} | {m['new_cases_empty_rate']}{mark}")
    print(f"\nChosen threshold (largest with no Recall@5 loss vs. no threshold): {chosen}")
    print("Score distribution:", json.dumps(score_distribution(rows)))

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "threshold_calibration.json").write_text(json.dumps({
        "note": "Calibration on the routing dataset; not an independent evaluation.",
        "selection_rule": "largest threshold with pooled Recall@5 >= Recall@5 without a threshold",
        "chosen_threshold": chosen, "top_k": TOP_K, "sizes": SIZES, "model_load_s": model_load_s,
        "pooled": pooled, "by_size": by_size, "score_distribution": score_distribution(rows),
    }, indent=2), encoding="utf-8")
    with (args.out / "case_scores.jsonl").open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps({**row, "ranked": row["ranked"][:10]}, ensure_ascii=False) + "\n")
    print(f"Saved results to {args.out}")


if __name__ == "__main__":
    main()
