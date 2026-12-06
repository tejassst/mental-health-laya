"""KG retrieval for one patient text: the facts that go into LAYA's kg_evidence field.

Three steps (report section 4.2):
  1. cue match        exact cue phrases from the graph (high precision, misses paraphrases)
  2. embedding match  patient sentences vs node definitions/examples (catches paraphrases)
  3. 1-hop expansion  confusable_with and child_of neighbours of what steps 1-2 found
Retrieved nodes are turned into short sentences, ranked (cue hits first) and cut to a
token budget so patient text + evidence fit LAYA's 512-token input.

k and threshold are tuned on the seed split only: run this file to see the grid.
"""
import os
import re
import sys
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kg import PARENT, TASKS, build_graph, cue_hits, load

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
# laya.common.state_room for a yes/no question carrying full KG criteria (definition, cues,
# look-alikes; ~64 words) is 391; keep a margin for the state's field names.
STATE_ROOM = 380
MIN_EVIDENCE = 32
# Graph node types searched for each task. Primary beliefs are reached through child_of.
TASK_TYPES = {"distortions": {"distortion"}, "primary": {"fine_belief"}, "fine": {"fine_belief"}}


@lru_cache(maxsize=1)
def laya_tokenizer():
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer
    cfg = hf_hub_download("convaiinnovations/laya", "tokenizer/tokenizer_config.json")
    hf_hub_download("convaiinnovations/laya", "tokenizer/tokenizer.json")
    return AutoTokenizer.from_pretrained(os.path.dirname(cfg))


def n_tokens(text):
    return len(laya_tokenizer()(text, add_special_tokens=False)["input_ids"])


def split_sentences(text):
    parts = re.split(r"\n+|(?<=[.!?])\s+", text)
    parts = [re.sub(r"^(Situation|Thoughts):\s*", "", p).strip() for p in parts]
    return [p for p in parts if len(p.split()) >= 3]


def thought_sentences(text):
    """Only the Thoughts part: distortions and beliefs live there, not in the situation."""
    m = re.search(r"Thoughts:(.*)", text, re.S)
    return split_sentences(m.group(1)) if m else []


def name(g, node):
    """How a node is written inside a fact."""
    kind = g.nodes[node]["type"]
    if kind == "fine_belief":
        return f'the belief "{node}"'
    if kind == "primary_belief":
        return f"{'an' if node[0] in 'aeiou' else 'a'} {node} belief"
    if kind == "symptom":
        return f"PHQ-9 {node} ({g.nodes[node]['definition'].rstrip('.')})"
    return node


def shorten(sentence, words=12):
    w = sentence.split()
    return " ".join(w[:words]) + ("..." if len(w) > words else "")


class Retriever:
    def __init__(self, g=None, model_name=EMBED_MODEL):
        from sentence_transformers import SentenceTransformer
        self.g = g if g is not None else build_graph()
        self.model = SentenceTransformer(model_name)
        # One embedding per definition and per example; a node scores its best-matching text.
        self.owners, texts = [], []
        for n, data in self.g.nodes(data=True):
            if data["type"] == "cue":
                continue
            for t in [data["definition"]] + data.get("examples", []):
                self.owners.append(n)
                texts.append(t)
        self.node_emb = self.model.encode(texts, normalize_embeddings=True)
        self._cache = {}

    def embed_scores(self, text):
        """{node: (cosine, best patient sentence)} for every non-cue node."""
        if text not in self._cache:
            sents = thought_sentences(text) or split_sentences(text) or [text]
            sims = self.model.encode(sents, normalize_embeddings=True) @ self.node_emb.T
            best = {}
            for j, node in enumerate(self.owners):
                i = int(np.argmax(sims[:, j]))
                if node not in best or sims[i, j] > best[node][0]:
                    best[node] = (float(sims[i, j]), sents[i])
            self._cache[text] = best
        return self._cache[text]

    def retrieve(self, text, types, k=3, threshold=0.35, expand=True):
        """Ranked hits: [{"node", "via", ...}], cue hits first, then embedding, then expansion."""
        g = self.g
        cues = {n: c for n, c in cue_hits(g, text).items() if g.nodes[n]["type"] in types}
        hits = [{"node": n, "via": "cue", "cues": c} for n, c in sorted(cues.items(), key=lambda x: -len(x[1]))]

        scored = [(s, n, sent) for n, (s, sent) in self.embed_scores(text).items()
                  if g.nodes[n]["type"] in types and s >= threshold]
        for s, n, sent in sorted(scored, reverse=True)[:k]:
            if n not in cues:
                hits.append({"node": n, "via": "embedding", "score": s, "sentence": sent})

        if expand:
            seen = {h["node"] for h in hits}
            for h in list(hits):
                for nb in g.successors(h["node"]):
                    rel = g.edges[h["node"], nb]["rel"]
                    if rel in ("confusable_with", "child_of") and nb not in seen:
                        hits.append({"node": nb, "via": rel, "source": h["node"]})
                        seen.add(nb)
        return hits

    def verbalize(self, hits):
        g = self.g
        facts = []
        for h in hits:
            if h["via"] == "cue":
                quoted = ", ".join(f'"{c}"' for c in h["cues"])
                facts.append(f"{quoted} signal{'s' if len(h['cues']) == 1 else ''} {name(g, h['node'])}.")
            elif h["via"] == "embedding":
                facts.append(f'"{shorten(h["sentence"])}" resembles {name(g, h["node"])}.')
            elif h["via"] == "confusable_with":
                facts.append(f"{h['source']} is easily confused with {h['node']}.")
            elif h["via"] == "child_of":
                facts.append(f"{name(g, h['source'])} is {name(g, h['node'])}.")
        # A fine belief found directly still gets its parent fact, so the hierarchy is visible.
        for h in hits:
            n = h["node"]
            if h["via"] in ("cue", "embedding") and n in PARENT:
                fact = f"{name(g, n)} is {name(g, PARENT[n])}."
                if fact not in facts:
                    facts.append(fact)
        return [f[0].upper() + f[1:] for f in facts]

    def evidence(self, text, task, k=3, threshold=0.35, budget=None):
        """The kg_evidence string for one item, cut to fit next to the patient text."""
        if budget is None:
            budget = max(MIN_EVIDENCE, STATE_ROOM - n_tokens(text))
        kept, used = [], 0
        for fact in self.verbalize(self.retrieve(text, TASK_TYPES[task], k, threshold)):
            cost = n_tokens(fact) + 1
            if used + cost > budget:
                break
            kept.append(fact)
            used += cost
        return " ".join(kept)


def recall(hits, item, task):
    """Share of gold labels among retrieved nodes, plus how many candidate labels were retrieved."""
    labels = set(TASKS[task][2])
    found = {h["node"] for h in hits} & labels
    return len(found & set(item["labels"])), len(item["labels"]), len(found)


if __name__ == "__main__":
    r = Retriever()
    print("Retrieval on the SEED split (never the test split).")
    print("recall = gold labels among retrieved nodes; n = candidate labels retrieved per item\n")
    for task in TASKS:
        items = load(task, "seed")
        print(f"{task}  ({len(TASKS[task][2])} labels, {sum(len(it['labels']) for it in items) / len(items):.1f} gold per item)")
        settings = [("cues + 1-hop", 0, 1.0)] + [(f"k={k} thr={t}", k, t) for k, t in product([1, 3, 5], [0.25, 0.35, 0.45])]
        for label, k, t in settings:
            found = gold = n = 0
            for it in items:
                a, b, c = recall(r.retrieve(it["text"], TASK_TYPES[task], k, t), it, task)
                found, gold, n = found + a, gold + b, n + c
            print(f"  {label:14s} recall {100 * found / gold:5.1f}%   n {n / len(items):4.1f}")
        print()

    it = load("fine", "seed")[0]
    print("Example kg_evidence (fine, seed item", it["id"] + "):")
    print(r.evidence(it["text"], "fine"))
