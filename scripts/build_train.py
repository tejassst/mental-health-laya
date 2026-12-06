"""Final training set: silver scores -> labels, in the same text format as CBT-Bench.

Reads data/processed/train_pool.jsonl, silver_pool.jsonl and silver_cutoffs.json (cut-offs
chosen on the seed items by silver_label.py). Writes data/processed/train.jsonl, one row per
text: {"id", "source", "text", "distortions", "primary", "fine", "human_distortions"}.
A task's labels are null when that text has none (PatternReframe beliefs).

Also checks the silver distortions against the human labels of Therapist Q&A and Sharma:
a second, much larger quality check than the 20 seed items.

    .venv/bin/python scripts/build_train.py
"""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from cbt_data import TASKS, load

PROCESSED = ROOT / "data" / "processed"


def read_jsonl(path):
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]


def main():
    pool = read_jsonl(PROCESSED / "train_pool.jsonl")
    silver = {r["id"]: r for r in read_jsonl(PROCESSED / "silver_pool.jsonl")}
    cuts = json.loads((PROCESSED / "silver_cutoffs.json").read_text(encoding="utf-8"))

    rows, missing = [], Counter()
    for r in pool:
        s = silver.get(r["id"])
        row = {"id": r["id"], "source": r["source"], "human_distortions": r["human_distortions"]}
        if s and s["situation"] and s["thoughts"]:
            row["text"] = f"Situation: {s['situation']}\nThoughts: {s['thoughts']}"
            for task in TASKS:
                row[task] = [l for l, v in s[task].items() if v >= cuts[task]]
        elif r["source"] == "reframe":  # one human label, no beliefs, no LLM pass
            row["text"] = f"Thoughts: {r['post']}"
            row.update(distortions=r["human_distortions"], primary=None, fine=None)
        else:
            missing[r["source"]] += 1
            continue
        rows.append(row)
    (PROCESSED / "train.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")

    print(f"wrote data/processed/train.jsonl: {len(rows)} texts"
          + (f"  (not yet silver-labelled, skipped: {dict(missing)})" if missing else ""))
    print(f"  by source: {dict(Counter(r['source'] for r in rows))}")
    print(f"\n  {'task':12s} {'texts':>6s} {'labels/text':>11s} {'seed gold/text':>14s}  rarest labels")
    for task, (_, _, labels) in TASKS.items():
        have = [r[task] for r in rows if r[task] is not None]
        counts = Counter(l for ls in have for l in ls)
        gold = load(task, "seed")
        rare = ", ".join(f"{l} {counts[l]}" for l in sorted(labels, key=lambda l: counts[l])[:3])
        print(f"  {task:12s} {len(have):6d} {sum(map(len, have)) / len(have):11.1f} "
              f"{sum(len(it['labels']) for it in gold) / len(gold):14.1f}  {rare}")

    print("\nSilver vs human distortion labels (Therapist Q&A annotated, Sharma):")
    for src in ("tqa", "sharma"):
        both = [r for r in rows if r["source"] == src and r["human_distortions"] is not None]
        labelled = [r for r in both if r["human_distortions"]]
        found = sum(l in r["distortions"] for r in labelled for l in r["human_distortions"])
        total = sum(len(r["human_distortions"]) for r in labelled)
        none = [r for r in both if not r["human_distortions"]]
        print(f"  {src:7s} human labels recovered by silver: {found}/{total} ({100 * found / max(total, 1):.0f}%)"
              f"   'no distortion' texts given silver labels: "
              f"{sum(bool(r['distortions']) for r in none)}/{len(none)}")


if __name__ == "__main__":
    main()
