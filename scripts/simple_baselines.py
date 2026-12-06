"""The "simple solution" rows of the Results table: no model at all.

- all-labels: predict every label for every item
- prior-top-k: always predict the k most frequent labels, where frequency comes
  from the seed split only (never the test set), and k is the median number of
  labels per seed item
"""
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from cbt_data import TASKS, load, to_multi_hot
from metrics import bootstrap_ci, macro_f1, weighted_f1

PUBLISHED_BEST = {"distortions": 45.3, "primary": 82.5, "fine": 58.2}

for task, (_, _, labels) in TASKS.items():
    test, seed = load(task, "test"), load(task, "seed")
    y = to_multi_hot([it["labels"] for it in test], labels)

    counts = Counter(l for it in seed for l in it["labels"])
    k = sorted(len(it["labels"]) for it in seed)[len(seed) // 2]
    top_k = [l for l, _ in counts.most_common(k)]

    print(f"\n{task}: {len(test)} test items, {len(labels)} labels, published best {PUBLISHED_BEST[task]}")
    for name, pred_labels in [("all-labels", labels), (f"prior-top-{k}", top_k)]:
        p = to_multi_hot([pred_labels] * len(test), labels)
        lo, hi = bootstrap_ci(y, p)
        print(f"  {name:14s} weighted F1 {weighted_f1(y, p):5.1f}  [95% CI {lo:4.1f}-{hi:4.1f}]  macro F1 {macro_f1(y, p):5.1f}")
