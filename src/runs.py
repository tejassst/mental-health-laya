"""Saved LAYA runs: P(yes) files under results/<run>/<split>/ and the seed-tuned thresholds."""
import json
from pathlib import Path

import numpy as np

from cbt_data import TASKS, to_multi_hot
from metrics import weighted_f1

RESULTS = Path(__file__).resolve().parent.parent / "results"
GRID = np.round(np.arange(0.01, 1.0, 0.01), 2)


def read_probs(run, split, task, mode, name=None):
    """(P(yes) array [items x labels], rows) from results/<run>/<split>/<name or task_mode>.jsonl."""
    path = RESULTS / run / split / f"{name or f'{task}_{mode}'}.jsonl"
    if not path.exists():
        return None
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]
    labels = TASKS[task][2]
    return np.array([[r["probs"][l] for l in labels] for r in rows]), rows


def best_threshold(probs, y):
    """Threshold maximising weighted F1; the middle of the best range if several tie."""
    scores = np.array([weighted_f1(y, (probs >= t).astype(int)) for t in GRID])
    best = GRID[np.isclose(scores, scores.max())]
    return float(best[len(best) // 2])


def seed_threshold(run, task, mode):
    """The one threshold per (run, task, mode) that every report number uses, tuned on seed."""
    probs, rows = read_probs(run, "seed", task, mode)
    return best_threshold(probs, np.array(to_multi_hot([r["labels"] for r in rows], TASKS[task][2])))
