"""Knowledge infusion (report section 4.3): turn one patient text into LAYA's input.

LAYA is not an LLM, so there is no prompt to paste context into. Its inputs are a state
(the patient text) and typed questions; we ask one yes/no ("noul") question per label.
LAYA builds a separate sequence for every question, so each label's KG knowledge goes into
that label's own question and labels never compete for room.

Modes (the rows of the results table / the "minus retrieval" ablation):
  none      bare question, no KG
  criteria  question + KG definition, look-alikes and cues (no retrieval)
  full      criteria + the evidence retrieve.py found for this label in this text
"""
from collections import defaultdict

from retrieve import TASK_TYPES, n_tokens
from kg import PARENT, PRIMARY, TASKS

MODES = ("none", "criteria", "full")
# LAYA's question head is capped at 192 tokens, and the two yes/no options take ~30 of them.
INS_BUDGET = 150
MAX_CUES = 6
MAX_FACTS = 4


def question_stem(g, task, label):
    if task == "distortions":
        return f"Do the patient's thoughts show the cognitive distortion {label}?"
    if task == "primary":
        return f"Does the patient hold a {label} core belief?"
    return f'Does the patient hold the core belief "{label}"?'


def criteria_parts(g, task, label):
    """KG knowledge about one label, as text pieces in priority order."""
    node = g.nodes[label]
    parts = [f"Definition: {node['definition']}"]
    if task == "distortions":
        alike = sorted(v for v in g.successors(label) if g.edges[label, v]["rel"] == "confusable_with")
        parts.append(f"Not to be confused with: {', '.join(alike)}.")
    elif task == "primary":
        children = [f for f, p in PARENT.items() if p == label]
        parts.append(f"It covers beliefs such as: {'; '.join(children)}.")
    else:
        parts.append(f"It is a {PARENT[label]} belief.")
    cues = [g.nodes[u]["text"] for u in g.predecessors(label) if g.nodes[u]["type"] == "cue"]
    if cues:
        parts.append(f"Typical cues: {', '.join(cues[:MAX_CUES])}.")
    return parts


def label_evidence(retriever, text, task):
    """{label: [facts]}: each retrieved fact is filed under the label its question is about."""
    labels = set(TASKS[task][2])
    groups = defaultdict(list)
    for h in retriever.retrieve(text, TASK_TYPES[task]):
        n = h["node"]
        # Primary questions are answered from fine-belief evidence (Beck's hierarchy).
        key = PARENT.get(n) if task == "primary" else n
        if key in labels:
            for fact in retriever.verbalize([h]):
                if fact not in groups[key]:
                    groups[key].append(fact)
    return groups


def fit(pieces, budget=INS_BUDGET):
    """Join pieces in order, dropping any that would push the text over the token budget."""
    out = []
    for p in pieces:
        if n_tokens(" ".join(out + [p])) <= budget:
            out.append(p)
    return " ".join(out)


def build_questions(g, task, mode, text=None, retriever=None):
    """LAYA question dict for one item: {label: {"type": "noul", "instructions": ...}}."""
    assert mode in MODES, mode
    evidence = label_evidence(retriever, text, task) if mode == "full" else {}
    questions = {}
    for label in TASKS[task][2]:
        pieces = [question_stem(g, task, label)]
        if mode == "full":
            facts = evidence.get(label, [])[:MAX_FACTS]
            pieces.append("Evidence from this text: " + (" ".join(facts) if facts
                          else "the knowledge graph found no direct evidence."))
        if mode != "none":
            pieces += criteria_parts(g, task, label)
        questions[label] = {"type": "noul", "instructions": fit(pieces)}
    return questions


if __name__ == "__main__":
    from kg import build_graph
    from retrieve import Retriever
    g = build_graph()
    r = Retriever(g)
    text = ("Situation: I failed one exam.\n"
            "Thoughts: I'm never going to get into grad school. I'm just not smart enough for anything.")
    for task, label in [("distortions", "fortune-telling"), ("distortions", "should statements"),
                        ("primary", "helpless"), ("fine", "I am incompetent")]:
        for mode in MODES:
            ins = build_questions(g, task, mode, text, r)[label]["instructions"]
            print(f"[{task} / {mode}] ({n_tokens(ins)} tokens)\n  {ins}\n")
