"""Results table: no-model baselines, KG keyword rules, zero-shot and fine-tuned LAYA with/without
the KG, the Sonnet silver labeller (test only), and paired bootstrap tests between them (test only).

LAYA gives P(yes) per label; a label is predicted when P(yes) >= a threshold. The threshold
is one per (task, mode), chosen on the seed split to maximise weighted F1, then applied
unchanged to --split. With --split seed the LAYA rows are therefore scored on the same 20
items the threshold was tuned on (optimistic); only --split test is a fair estimate.

    .venv/bin/python scripts/table2.py --split seed
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "kg"))
from cbt_data import TASKS, load, to_multi_hot
from kg import build_graph, predict_labels
from metrics import bootstrap_ci, macro_f1, paired_bootstrap, weighted_f1

PUBLISHED_BEST = {"distortions": 45.3, "primary": 82.5, "fine": 58.2}
ROWS = [("zeroshot", "none", "LAYA zero-shot (no KG)"), ("zeroshot", "criteria", "LAYA + KG criteria"),
        ("zeroshot", "full", "LAYA + KG criteria + retrieval"),
        ("finetuned", "none", "LAYA fine-tuned (no KG)"), ("finetuned", "criteria", "LAYA ft + KG criteria"),
        ("finetuned", "full", "LAYA ft + KG criteria + retrieval")]
GRID = np.round(np.arange(0.01, 1.0, 0.01), 2)
# The silver labeller run on the test posts (silver_label.py --items test), cut with the seed cut-offs.
SONNET = ROOT / "results" / "sonnet" / "silver_test.jsonl"
CUTS = json.loads((ROOT / "data" / "processed" / "silver_cutoffs.json").read_text(encoding="utf-8"))
NAMES = {("zeroshot", "none"): "zero-shot", ("finetuned", "none"): "ft",
         ("finetuned", "criteria"): "ft+criteria", ("finetuned", "full"): "ft+full", "sonnet": "Sonnet"}
PAIRS = [(("finetuned", "none"), ("zeroshot", "none")),        # does fine-tuning help?
         (("finetuned", "criteria"), ("finetuned", "none")),   # do KG criteria help a trained model?
         (("finetuned", "full"), ("finetuned", "none")),
         (("finetuned", "full"), ("finetuned", "criteria")),   # does retrieval add to criteria?
         (("finetuned", "none"), "sonnet"),                     # student vs teacher
         (("finetuned", "criteria"), "sonnet"),
         (("finetuned", "full"), "sonnet")]


def read_probs(run, split, task, mode):
    path = ROOT / "results" / run / split / f"{task}_{mode}.jsonl"
    if not path.exists():
        return None
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]
    labels = TASKS[task][2]
    return np.array([[r["probs"][l] for l in labels] for r in rows]), rows


def read_sonnet(items, task, labels):
    """Sonnet's 0-100 scores in item order, or None if any test post is missing."""
    rows = {r["id"]: r for r in map(json.loads, SONNET.read_text(encoding="utf-8").splitlines())}
    if any(str(it["id"]) not in rows for it in items):
        return None
    return np.array([[rows[str(it["id"])][task][l] for l in labels] for it in items])


def best_threshold(probs, y):
    """Threshold maximising weighted F1; the middle of the best range if several tie."""
    scores = np.array([weighted_f1(y, (probs >= t).astype(int)) for t in GRID])
    best = GRID[np.isclose(scores, scores.max())]
    return float(best[len(best) // 2])


def macro_auroc(y, probs):
    """Threshold-free: how well P(yes) ranks positives above negatives, averaged over labels."""
    cols = [j for j in range(y.shape[1]) if 0 < y[:, j].sum() < len(y)]
    return 100 * np.mean([roc_auc_score(y[:, j], probs[:, j]) for j in cols]) if cols else float("nan")


def line(name, y, pred, probs=None, note=""):
    lo, hi = bootstrap_ci(y, pred)
    auc = f"{macro_auroc(y, probs):5.1f}" if probs is not None else "    -"
    print(f"  {name:32s} {weighted_f1(y, pred):5.1f} [{lo:4.1f}-{hi:4.1f}]  {macro_f1(y, pred):5.1f}  {auc}  {note}")


parser = argparse.ArgumentParser()
parser.add_argument("--split", default="seed", choices=["seed", "test"])
args = parser.parse_args()

g = build_graph()
print(f"Split: {args.split}" + ("  (LAYA thresholds were tuned on these same items)" if args.split == "seed" else ""))
for task, (_, _, labels) in TASKS.items():
    items = load(task, args.split)
    y = np.array(to_multi_hot([it["labels"] for it in items], labels))
    print(f"\n{task}: {len(items)} items, {len(labels)} labels   published best LLM: {PUBLISHED_BEST[task]}")
    print(f"  {'method':32s} weighted F1 [95% CI]  macro  AUROC")
    line("all labels (no model)", y, np.ones_like(y))
    line("KG keyword rules", y, np.array(to_multi_hot([predict_labels(g, it["text"], task) for it in items], labels)))
    preds = {}
    for results, mode, name in ROWS:
        seed, run = read_probs(results, "seed", task, mode), read_probs(results, args.split, task, mode)
        if seed is None or run is None:
            print(f"  {name:32s} (not run yet: results/{results}/{{seed,{args.split}}})")
            continue
        assert [r["id"] for r in run[1]] == [it["id"] for it in items]
        y_seed = np.array(to_multi_hot([r["labels"] for r in seed[1]], labels))
        t = best_threshold(seed[0], y_seed)
        preds[(results, mode)] = (run[0] >= t).astype(int)
        line(name, y, preds[(results, mode)], run[0], f"threshold {t:.2f}")
    if args.split == "test" and SONNET.exists():
        scores = read_sonnet(items, task, labels)
        if scores is None:
            print(f"  {'Sonnet labeller (teacher)':32s} (some test posts not labelled: rerun silver_label.py --items test)")
        else:
            preds["sonnet"] = (scores >= CUTS[task]).astype(int)
            line("Sonnet labeller (teacher)", y, preds["sonnet"], scores / 100, f"cut-off {CUTS[task]:.0f} (seed)")

    if args.split == "test":
        print(f"  paired bootstrap, weighted F1 difference A - B [95% CI], two-sided p:")
        for a, b in PAIRS:
            if a in preds and b in preds:
                d, lo, hi, p = paired_bootstrap(y, preds[a], preds[b])
                print(f"    {NAMES[a]:>14s} - {NAMES[b]:14s} {d:+5.1f} [{lo:+5.1f} {hi:+5.1f}]  p={p:.3f}")
