"""Silver labels: an LLM (Claude Sonnet via the claude CLI) labels patient posts using the KG.

CBT-Bench has no belief training data, so an LLM reads each post with the knowledge graph's
definitions as criteria and returns, in one JSON object per post:
  situation, thoughts   rewritten in CBT-Bench's style, so training inputs look like test inputs
  distortions, primary, fine   a 0-100 score for every label of the three tasks
Scores are turned into labels with one cut-off per task, chosen on the seed items.
No CBT-Bench item is ever shown as an example, so the seed check below is not contaminated.

  --items seed   the CBT-Bench seed items: how good are the silver labels? (run this first)
  --items pool   data/processed/train_pool.jsonl from build_pool.py (--sources picks which)
  --items test   the CBT-Bench test items: the labeller itself as a baseline (scored by table2.py
                 with the seed cut-offs; written to results/sonnet/, never used for training)

Output: data/processed/silver_<items>.jsonl. Finished ids are skipped, so a run resumes.

    .venv/bin/python scripts/silver_label.py --items seed
"""
import argparse
import json
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "kg"))
from cbt_data import DISTORTIONS, FINE, PARENT, PRIMARY, RAW, TASKS, load, to_multi_hot
from kg import DISTORTION_INFO, FINE_INFO, PRIMARY_INFO
from metrics import macro_f1, weighted_f1

PROCESSED = ROOT / "data" / "processed"
MODEL = "sonnet"
BATCH_CHARS = 6000  # posts per call: as many as fit in about this many characters
MAX_BATCH = 10
TRIES = 3
GRID = np.arange(5, 100, 5)


def system_prompt():
    dist = "\n".join(f"- {d}: {DISTORTION_INFO[d]['definition']}" for d in DISTORTIONS)
    prim = "\n".join(f"- {p}: {PRIMARY_INFO[p]['definition']}" for p in PRIMARY)
    fine = "\n".join(f"- {f} ({PARENT[f]}): {FINE_INFO[f]['definition']}" for f in FINE)
    return f"""You are an expert CBT clinician annotating patient posts for a research dataset.

For each post, do two things in order.

1. Rewrite it in two fields, both in the patient's first person:
   - "situation": the facts of what is happening, in 1-4 plain sentences.
   - "thoughts": the patient's automatic thoughts that the post states or clearly implies,
     3-6 short lines separated by "\\n". Do not add thoughts the post gives no basis for.

2. Score every label from 0 to 100: how likely a CBT expert annotator would mark it for this
   post. Annotators mark a label whenever the post shows it, even mildly or by implication, so
   most posts get several distortions and several beliefs. Score each label on its own.
   - "distortions": cognitive distortions:
{dist}
   - "primary": core beliefs:
{prim}
   - "fine": fine-grained core beliefs (parent in brackets):
{fine}

Use the label names exactly as written above, and score every one of them. Reply with only a
JSON array, one object per post, in the input order: {{"id": ..., "situation": ...,
"thoughts": ..., "distortions": {{label: score, ...}}, "primary": {{...}}, "fine": {{...}}}}.
No other text."""


SYSTEM = system_prompt()
LISTS = {"distortions": DISTORTIONS, "primary": PRIMARY, "fine": FINE}


def call_claude(posts):
    """One CLI call for a batch of {"id", "post"}; returns the parsed list or raises."""
    cmd = ["claude", "-p", "--model", MODEL, "--system-prompt", SYSTEM, "--tools", "",
           "--strict-mcp-config", "--setting-sources", "", "--settings", '{"disableAllHooks":true}',
           "--disable-slash-commands", "--no-session-persistence", "--output-format", "json"]
    msg = json.dumps([{"id": p["id"], "post": p["post"]} for p in posts], ensure_ascii=False)
    res = subprocess.run(cmd, input=msg, capture_output=True, text=True, timeout=600,
                         cwd=PROCESSED)  # outside the repo: no project instructions loaded
    if res.returncode != 0:
        raise RuntimeError(res.stderr[-500:] or res.stdout[-500:])
    out = json.loads(res.stdout)
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", out["result"].strip())
    return json.loads(text), out.get("total_cost_usd", 0.0)


def clean(rec, post):
    """{"id", "situation", "thoughts", <task>: {label: score 0-100}}; raises if a label is missing."""
    row = {"id": post["id"], "situation": str(rec.get("situation", "")).strip(),
           "thoughts": str(rec.get("thoughts", "")).strip()}
    for key, allowed in LISTS.items():
        given = {str(k).replace("’", "'").lower(): v for k, v in (rec.get(key) or {}).items()}
        row[key] = {a: float(given[a.replace("’", "'").lower()]) for a in allowed}
    return row


def label_batch(posts):
    """Labels for one batch; retries, then falls back to one post per call."""
    err = ""
    for attempt in range(TRIES):
        try:
            recs, cost = call_claude(posts)
            by_id = {str(r.get("id")): r for r in recs}
            return [clean(by_id[p["id"]], p) for p in posts], cost
        except Exception as e:  # CLI error, timeout, unparseable reply, or a missing post/label
            err = str(e)[-200:]
        time.sleep(5 * (attempt + 1))
    if len(posts) > 1:
        rows, cost = [], 0.0
        for p in posts:
            r, c = label_batch([p])
            rows += r
            cost += c
        return rows, cost
    print(f"  giving up on {posts[0]['id']}: {err}", flush=True)
    return [], 0.0


def batches(posts):
    out, cur, size = [], [], 0
    for p in posts:
        if cur and (size + len(p["post"]) > BATCH_CHARS or len(cur) == MAX_BATCH):
            out.append(cur)
            cur, size = [], 0
        cur.append(p)
        size += len(p["post"])
    return out + ([cur] if cur else [])


def bench_posts(split):
    """Each CBT-Bench item of a split once, as the raw post (the same input the pool posts get)."""
    posts = {}
    for prefix, _, _ in TASKS.values():
        for r in json.loads((RAW / f"{prefix}_{split}.json").read_text(encoding="utf-8")):
            posts[str(r["id"])] = {"id": str(r["id"]), "post": r["ori_text"].strip()}
    return list(posts.values())


def best_threshold(y, scores):
    """Cut-off (0-100) maximising weighted F1; the middle of the best range if several tie."""
    f1 = np.array([weighted_f1(y, (scores >= t).astype(int)) for t in GRID])
    best = GRID[np.isclose(f1, f1.max())]
    return float(best[len(best) // 2])


def score_seed(path):
    """Silver vs gold on the seed items; writes the per-task cut-offs used for the pool."""
    from sklearn.metrics import roc_auc_score
    rows = {r["id"]: r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())}
    print(f"\nSilver labels vs CBT-Bench gold on the seed items (model: {MODEL})")
    print(f"  {'task':12s} {'n':>3s} {'cut':>4s}  {'wF1':>5s} {'macro':>5s} {'AUROC':>5s}  {'wF1@50':>6s}"
          f"  {'all-labels':>10s}  {'gold/item':>9s} {'silver/item':>11s}")
    cuts = {}
    for task, (_, _, labels) in TASKS.items():
        items = [it for it in load(task, "seed") if str(it["id"]) in rows]
        y = np.array(to_multi_hot([it["labels"] for it in items], labels))
        s = np.array([[rows[str(it["id"])][task][l] for l in labels] for it in items])
        cuts[task] = t = best_threshold(y, s)
        p = (s >= t).astype(int)
        cols = [j for j in range(len(labels)) if 0 < y[:, j].sum() < len(y)]
        auc = 100 * np.mean([roc_auc_score(y[:, j], s[:, j]) for j in cols])
        print(f"  {task:12s} {len(items):3d} {t:4.0f}  {weighted_f1(y, p):5.1f} {macro_f1(y, p):5.1f} {auc:5.1f}"
              f"  {weighted_f1(y, (s >= 50).astype(int)):6.1f}  {weighted_f1(y, np.ones_like(y)):10.1f}"
              f"  {y.sum(1).mean():9.1f} {p.sum(1).mean():11.1f}")
    print("  (cut tuned on these same 20 items, so wF1 is optimistic; wF1@50 uses a fixed cut)")
    (PROCESSED / "silver_cutoffs.json").write_text(json.dumps(cuts, indent=1) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", choices=["seed", "pool", "test"], required=True)
    ap.add_argument("--sources", nargs="+", default=["tqa", "tqa_raw", "sharma"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=None, help="label only the first N (for a dry run)")
    args = ap.parse_args()

    if args.items in ("seed", "test"):
        posts = bench_posts(args.items)
    else:
        pool = map(json.loads, (PROCESSED / "train_pool.jsonl").read_text(encoding="utf-8").splitlines())
        posts = [{"id": r["id"], "post": r["post"]} for r in pool if r["source"] in args.sources]
    out = PROCESSED / f"silver_{args.items}.jsonl"
    if args.items == "test":
        out = ROOT / "results" / "sonnet" / "silver_test.jsonl"
        out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["id"] for l in out.read_text(encoding="utf-8").splitlines()} if out.exists() else set()
    todo = [p for p in posts if p["id"] not in done][:args.limit]
    work = batches(todo)
    print(f"{len(posts)} posts, {len(done)} already labelled, {len(todo)} to go in {len(work)} calls", flush=True)

    start, cost, n = time.time(), 0.0, 0
    with ThreadPoolExecutor(args.workers) as pool, open(out, "a", encoding="utf-8") as f:
        futures = [pool.submit(label_batch, b) for b in work]
        for k, fut in enumerate(as_completed(futures), 1):
            rows, c = fut.result()
            cost += c
            n += len(rows)
            f.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
            f.flush()
            if k % 10 == 0 or k == len(work):
                print(f"  {k}/{len(work)} calls  {n} posts  {time.time() - start:6.0f}s  ${cost:.2f}", flush=True)
    if args.items == "seed":
        score_seed(out)


if __name__ == "__main__":
    main()
