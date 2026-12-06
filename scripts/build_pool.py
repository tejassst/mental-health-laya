"""Training pool: every usable patient text, with all CBT-Bench items removed.

Sources (all public):
  tqa      Therapist Q&A posts annotated by Shreevastava & Foltz (dominant + secondary distortion)
  tqa_raw  Therapist Q&A posts nobody annotated (text only; labelled later by silver_label.py)
  sharma   Sharma et al. 2023 thinking traps: short situation + thought, multi-label
  reframe  Maddela et al. 2023 PatternReframe: crowdsourced thoughts, one pattern each

CBT-Bench items come from Therapist Q&A, so a post is dropped if its id is a CBT-Bench id
(any task, seed or test), if its text equals a CBT-Bench text, if it shares a 10-word run
with one, or if its embedding is within NEAR_DUP cosine of one. Seed items are dropped too:
they are our dev set for checking silver labels and tuning thresholds.

    .venv/bin/python scripts/build_pool.py
"""
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from cbt_data import DISTORTIONS, RAW, TASKS

DATA = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed" / "train_pool.jsonl"
NEAR_DUP = 0.85
SHINGLE = 10

# Other datasets' names for CBT-Bench's ten distortions. Labels with no counterpart
# (blaming, comparing, "negative feeling or emotion") are dropped, not guessed.
LABEL_MAP = {
    "all-or-nothing thinking": "all-or-nothing thinking",
    "black-and-white or polarized thinking / all or nothing thinking": "all-or-nothing thinking",
    "overgeneralization": "overgeneralization", "overgeneralizing": "overgeneralization",
    "mental filter": "mental filter", "mental filtering": "mental filter",
    "disqualifying the positive": "mental filter", "discounting the positive": "mental filter",
    "should statements": "should statements",
    "labeling": "labeling", "labeling and mislabeling": "labeling",
    "personalization": "personalization", "personalizing": "personalization",
    "magnification": "magnification", "catastrophizing": "magnification",
    "emotional reasoning": "emotional reasoning",
    "mind reading": "mind reading", "jumping to conclusions: mind reading": "mind reading",
    "fortune-telling": "fortune-telling", "fortune telling": "fortune-telling",
    "jumping to conclusions: fortune-telling": "fortune-telling",
}
NO_DISTORTION = {"no distortion", "not distorted"}
assert set(LABEL_MAP.values()) == set(DISTORTIONS)


def norm(text):
    return re.sub(r"\s+", " ", str(text).lower().replace("’", "'")).strip()


def shingles(text):
    w = norm(text).split()
    return {" ".join(w[i:i + SHINGLE]) for i in range(len(w) - SHINGLE + 1)}


def map_labels(names):
    """Map one source's label names; None means the item had no distortion."""
    out = []
    for n in names:
        n = norm(n)
        if n in LABEL_MAP and LABEL_MAP[n] not in out:
            out.append(LABEL_MAP[n])
    return out


def bench_items():
    """Every CBT-Bench item, seed and test, across the three tasks."""
    items = {}
    for prefix, _, _ in TASKS.values():
        for split in ("seed", "test"):
            for r in json.loads((RAW / f"{prefix}_{split}.json").read_text(encoding="utf-8")):
                items[str(r["id"])] = r["ori_text"]
    return items


def load_tqa():
    ann = {}
    with open(DATA / "therapist-qa" / "Annotated_data.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            names = [r["Dominant Distortion"], r["Secondary Distortion (Optional)"]]
            ann[r["Id_Number"]] = [] if norm(names[0]) in NO_DISTORTION else map_labels(n for n in names if n)
    rows, seen = [], set()
    with open(DATA / "therapist-qa" / "Therapist_responses.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            key = norm(r["Question"])
            if key in seen:  # the same post asked twice: keep the first copy
                continue
            seen.add(key)
            i = r["Id_Number"]
            rows.append({"id": f"tqa:{i}", "bench_id": i, "source": "tqa" if i in ann else "tqa_raw",
                         "post": r["Question"].strip(), "human_distortions": ann.get(i)})
    return rows


def load_sharma():
    """One row per thought; the jsonl repeats a thought once per thinking trap."""
    by_prompt = {}
    for line in (DATA / "reframing" / "thinking_traps.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        by_prompt.setdefault(r["prompt"].removesuffix("->").strip(), []).append(r["completion"].strip())
    rows = []
    for k, (text, names) in enumerate(by_prompt.items()):
        human = [] if any(norm(n) in NO_DISTORTION for n in names) else map_labels(names)
        rows.append({"id": f"sharma:{k}", "source": "sharma", "post": text, "human_distortions": human})
    return rows


def load_reframe():
    rows, seen = [], set()
    folder = DATA / "pattern-reframe" / "reframe_thoughts_dataset"
    for split in ("train", "valid", "test"):
        for line in (folder / f"{split}.txt").read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if norm(r["thought"]) in seen:
                continue
            seen.add(norm(r["thought"]))
            rows.append({"id": f"reframe:{len(rows)}", "source": "reframe", "post": r["thought"].strip(),
                         "human_distortions": map_labels([r["pattern"]])})
    return rows


def main():
    from sentence_transformers import SentenceTransformer
    bench = bench_items()
    bench_norm = {norm(t) for t in bench.values()}
    bench_sh = set().union(*(shingles(t) for t in bench.values()))
    rows = load_tqa() + load_sharma() + load_reframe()

    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    b_emb = model.encode(list(bench.values()), normalize_embeddings=True, batch_size=64)
    r_emb = model.encode([r["post"] for r in rows], normalize_embeddings=True, batch_size=64)
    nearest = (r_emb @ b_emb.T).max(axis=1)

    kept, dropped, border = [], Counter(), []
    for r, sim in zip(rows, nearest):
        if r.get("bench_id") in bench:
            why = "CBT-Bench id"
        elif norm(r["post"]) in bench_norm:
            why = "same text"
        elif shingles(r["post"]) & bench_sh:
            why = f"shares {SHINGLE} words"
        elif sim >= NEAR_DUP:
            why = f"cosine >= {NEAR_DUP}"
        else:
            why = None
            if sim >= 0.75:
                border.append((float(sim), r["id"], r["post"][:90]))
        if why:
            dropped[(r["source"], why)] += 1
            continue
        r.pop("bench_id", None)
        r["max_bench_cosine"] = round(float(sim), 3)
        kept.append(r)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept), encoding="utf-8")
    print(f"CBT-Bench items (all tasks, seed + test): {len(bench)}")
    print("dropped:")
    for (src, why), n in sorted(dropped.items()):
        print(f"  {src:8s} {why:18s} {n:5d}")
    print("kept:")
    for src, n in Counter(r["source"] for r in kept).items():
        print(f"  {src:8s} {n:5d}")
    print(f"wrote {OUT.relative_to(ROOT)} ({len(kept)} texts)")
    print(f"\nclosest kept texts (cosine 0.75-{NEAR_DUP}), for a manual look: {len(border)}")
    for s, i, t in sorted(border, reverse=True)[:8]:
        print(f"  {s:.3f} {i:12s} {t}")


if __name__ == "__main__":
    main()
