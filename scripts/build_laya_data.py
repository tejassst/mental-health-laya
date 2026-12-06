"""LAYA fine-tuning files: train.jsonl (and the seed items, for eval) as {state, questions, expected}.

One file per infusion mode, so each mode is trained with the same questions it is tested with:
data/processed/laya/train_<mode>.jsonl and seed_<mode>.jsonl. Every text becomes one row with
a yes/no question per label of each task it has labels for. Question ids are "<task>/<label>"
(LAYA does not read the id, so this only keeps "helpless" and "I am helpless" apart).
The test split is never read.

    .venv/bin/python scripts/build_laya_data.py
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "kg"))
from cbt_data import TASKS, load
from infuse import MODES, build_questions
from kg import build_graph

OUT = ROOT / "data" / "processed" / "laya"


def laya_row(g, retriever, mode, rid, text, labels_by_task):
    questions, expected = {}, {}
    for task, labels in labels_by_task.items():
        if labels is None:
            continue
        for label, q in build_questions(g, task, mode, text, retriever).items():
            questions[f"{task}/{label}"] = q
            expected[f"{task}/{label}"] = label in labels
    return {"id": rid, "state": text, "questions": questions, "expected": expected}


def seed_rows():
    """CBT-Bench seed items, merged by id across the three tasks."""
    by_id = {}
    for task in TASKS:
        for it in load(task, "seed"):
            row = by_id.setdefault(it["id"], {"text": it["text"], "labels": {}})
            row["labels"][task] = it["labels"]
    return by_id


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", nargs="+", default=list(MODES), choices=list(MODES))
    args = ap.parse_args()

    g = build_graph()
    retriever = None
    if "full" in args.modes:
        from retrieve import Retriever
        retriever = Retriever(g)
    train = [json.loads(l) for l in (ROOT / "data" / "processed" / "train.jsonl").open(encoding="utf-8")]
    seed = seed_rows()
    OUT.mkdir(parents=True, exist_ok=True)

    for mode in args.modes:
        for name, rows in (
            ("train", [laya_row(g, retriever, mode, r["id"], r["text"], {t: r[t] for t in TASKS})
                       for r in train]),
            ("seed", [laya_row(g, retriever, mode, rid, s["text"], s["labels"])
                      for rid, s in seed.items()]),
        ):
            path = OUT / f"{name}_{mode}.jsonl"
            path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
            n_q = sum(len(r["questions"]) for r in rows)
            n_yes = sum(sum(r["expected"].values()) for r in rows)
            print(f"{path.relative_to(ROOT)}: {len(rows)} texts, {n_q} questions, "
                  f"{100 * n_yes / n_q:.1f}% yes", flush=True)


if __name__ == "__main__":
    main()
