"""Run off-the-shelf LAYA (no fine-tuning) on CBT-Bench, with and without KG infusion.

Writes one JSONL per (task, mode) to results/zeroshot/<split>/ with P(yes) for every label,
so thresholds and metrics are computed afterwards by scripts/table2.py. Finished files are
skipped, so an interrupted run resumes where it stopped.

    .venv/bin/python scripts/run_zeroshot.py --split seed

A fine-tuned checkpoint (scripts/train_laya.sbatch) is scored the same way, into results/<name>/:

    python scripts/run_zeroshot.py --split test --model ckpt/criteria --modes criteria --name finetuned
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "kg"))
from cbt_data import TASKS, load
from infuse import MODES, build_questions
from kg import build_graph

parser = argparse.ArgumentParser()
parser.add_argument("--split", default="seed", choices=["seed", "test"])
parser.add_argument("--tasks", nargs="+", default=list(TASKS), choices=list(TASKS))
parser.add_argument("--modes", nargs="+", default=list(MODES), choices=list(MODES))
parser.add_argument("--model", default="convaiinnovations/laya", help="checkpoint dir or HF id")
parser.add_argument("--name", default="zeroshot", help="results/<name>/<split>/")
parser.add_argument("--parents", action="store_true",
                    help="ask the primary-belief questions on the fine-belief items instead, for the "
                         "hierarchy check (writes fine_parents_<mode>.jsonl)")
args = parser.parse_args()

from laya import Agent
from retrieve import Retriever

g = build_graph()
retriever = Retriever(g)
agent = Agent(args.model)
out_dir = ROOT / "results" / args.name / args.split
out_dir.mkdir(parents=True, exist_ok=True)

# (items from, questions for, file name): the hierarchy check needs primary answers on fine items.
jobs = [("fine", "primary", "fine_parents")] if args.parents else [(t, t, t) for t in args.tasks]
for task, q_task, fname in jobs:
    items = load(task, args.split)
    for mode in args.modes:
        path = out_dir / f"{fname}_{mode}.jsonl"
        if path.exists():
            print(f"skip {path.relative_to(ROOT)} (exists)")
            continue
        start, rows, truncated = time.time(), [], 0
        for it in items:
            qs = build_questions(g, q_task, mode, it["text"], retriever)
            res = agent.system_one(it["text"], qs)
            truncated += res["usage"]["truncated"]
            rows.append({"id": it["id"], "labels": it["labels"],
                         "probs": {l: res["answers"][l]["noul"] for l in qs},
                         "truncated": res["usage"]["truncated"]})
        tmp = path.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        tmp.rename(path)
        print(f"{fname:12s} {mode:9s} {len(items)} items  {time.time() - start:6.1f}s  "
              f"truncated states: {truncated}", flush=True)
