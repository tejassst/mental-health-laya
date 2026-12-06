"""Load CBT-Bench Level II tasks in one common format.

Every item becomes {"id", "text", "labels"}, where "labels" is a list of label
names. Label lists and their order are copied from the official CBT-Bench
constants.py so our scores match the published ones.
"""
import json
from pathlib import Path

RAW = Path(__file__).resolve().parent.parent / "data" / "raw" / "cbt-bench"

DISTORTIONS = ["all-or-nothing thinking", "overgeneralization", "mental filter",
               "should statements", "labeling", "personalization", "magnification",
               "emotional reasoning", "mind reading", "fortune-telling"]
PRIMARY = ["helpless", "unlovable", "worthless"]
FINE = ["I am incompetent", "I am helpless", "I am powerless, weak, vulnerable",
        "I am a victim", "I am needy", "I am trapped", "I am out of control",
        "I am a failure, loser", "I am defective",
        "I am unlovable", "I am unattractive", "I am undesirable, unwanted",
        "I am bound to be rejected", "I am bound to be abandoned", "I am bound to be alone",
        "I am worthless, waste", "I am immoral", "I am bad - dangerous, toxic, evil",
        "I don’t deserve to live"]

# Beck's belief tree: the official FINE order is grouped 9 / 6 / 4 by parent.
PARENT = {f: "helpless" for f in FINE[:9]}
PARENT.update({f: "unlovable" for f in FINE[9:15]})
PARENT.update({f: "worthless" for f in FINE[15:]})

TASKS = {
    # name: (file prefix, label field, label list)
    "distortions": ("distortions", "distortions", DISTORTIONS),
    "primary": ("core_major", "core_belief_major", PRIMARY),
    "fine": ("core_fine", "core_belief_fine_grained", FINE),
}


def make_text(item):
    """Model input, the same two fields the official CBT-Bench prompts use."""
    return f"Situation: {item['situation']}\nThoughts: {item['thoughts']}"


def load(task, split="test"):
    """split is "test" (the benchmark) or "seed" (20 labelled examples)."""
    prefix, field, labels = TASKS[task]
    raw = json.loads((RAW / f"{prefix}_{split}.json").read_text(encoding="utf-8"))
    items = []
    for r in raw:
        unknown = set(r[field]) - set(labels)
        if unknown:
            raise ValueError(f"{task}/{r['id']}: unknown labels {unknown}")
        items.append({"id": r["id"], "text": make_text(r), "labels": r[field]})
    return items


def to_multi_hot(label_lists, labels):
    index = {l: i for i, l in enumerate(labels)}
    rows = []
    for ls in label_lists:
        row = [0] * len(labels)
        for l in ls:
            row[index[l]] = 1
        rows.append(row)
    return rows
