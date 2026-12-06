"""Hand-built CBT knowledge graph: distortions, core beliefs, PHQ-9 symptoms, cue phrases.

Node ids for distortions and beliefs are the exact label strings from cbt_data,
so graph nodes and benchmark labels always line up. Edge "rel" is one of:
  signals          cue -> distortion / fine belief / symptom
  child_of         fine belief -> primary belief
  confusable_with  distortion <-> distortion (stored both ways)
  associated_with  belief / distortion -> PHQ-9 symptom

Content is written from CBT textbooks, not from CBT-Bench items. The seed split is
only used below to measure cue coverage; the test split is never read here.
"""
import re
import sys
from collections import Counter
from pathlib import Path

import networkx as nx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from cbt_data import DISTORTIONS, FINE, PARENT, PRIMARY, TASKS, load, to_multi_hot

# Cues are matched lowercase on whole words, with curly apostrophes made straight.
DISTORTION_INFO = {
    "all-or-nothing thinking": {
        "definition": "Seeing things in black-and-white categories: anything short of perfect counts as a total failure.",
        "cues": ["completely", "totally", "perfect", "perfectly", "ruined", "entirely",
                 "total failure", "complete failure", "all or nothing", "nothing at all"],
        "examples": ["I made one mistake in the presentation, so it was a complete failure."],
    },
    "overgeneralization": {
        "definition": "Treating a single negative event as a never-ending pattern of defeat.",
        "cues": ["always", "never", "every time", "everything", "nothing ever", "no one ever",
                 "everyone", "nobody", "all the time", "happens again"],
        "examples": ["I failed one exam, so I fail at everything I try."],
    },
    "mental filter": {
        "definition": "Picking out one negative detail and dwelling on it so the whole situation looks negative.",
        "cues": ["the only thing", "all i can think about", "can't stop thinking about",
                 "keep thinking about", "can't get over", "the one thing", "doesn't matter that"],
        "examples": ["My review was good overall, but all I can think about is the one criticism."],
    },
    "should statements": {
        "definition": "Holding rigid rules about how oneself or others must behave, leading to guilt or anger when they are broken.",
        "cues": ["should", "shouldn't", "must", "mustn't", "ought to", "supposed to",
                 "have to", "should have", "shouldn't have"],
        "examples": ["I should be able to handle this on my own without asking for help."],
    },
    "labeling": {
        "definition": "Attaching a fixed, global label to oneself or others instead of describing a specific behaviour.",
        "cues": ["loser", "idiot", "stupid", "pathetic", "failure", "useless", "worthless",
                 "i'm a", "i am a", "he's a", "she's a", "jerk"],
        "examples": ["I forgot her birthday. I'm such an idiot."],
    },
    "personalization": {
        "definition": "Seeing oneself as the cause of a negative event that one was not mainly responsible for.",
        "cues": ["my fault", "because of me", "i caused", "to blame", "blame myself",
                 "if only i had", "if only i hadn't", "i made them", "i made him", "i made her"],
        "examples": ["My son is struggling at school; it's my fault for being a bad parent."],
    },
    "magnification": {
        "definition": "Exaggerating the importance of a problem or a mistake (or shrinking one's strengths), often to catastrophe.",
        "cues": ["terrible", "horrible", "awful", "disaster", "catastrophe", "the worst",
                 "unbearable", "can't stand", "end of the world", "can't handle", "ruined my life"],
        "examples": ["I stumbled over one word in my speech; it was a total disaster."],
    },
    "emotional reasoning": {
        "definition": "Taking one's feelings as evidence of the truth: I feel it, so it must be true.",
        "cues": ["i feel like", "feels like", "because i feel", "i feel so", "i just know",
                 "deep down", "i can feel it", "my gut"],
        "examples": ["I feel like a burden, so I must be one."],
    },
    "mind reading": {
        "definition": "Assuming one knows what others are thinking, usually something negative about oneself, without evidence.",
        "cues": ["they think", "he thinks", "she thinks", "everyone thinks", "people think",
                 "must think", "probably thinks", "hates me", "doesn't like me", "judging me",
                 "looks down on me", "laughing at me"],
        "examples": ["She didn't text back; she must think I'm annoying."],
    },
    "fortune-telling": {
        "definition": "Predicting that things will turn out badly and treating the prediction as established fact.",
        "cues": ["will never", "never going to", "going to fail", "will fail", "i'll never",
                 "i'll end up", "i will end up", "bound to", "won't get better", "never get better",
                 "it won't work", "what if", "will leave me"],
        "examples": ["I'm never going to get into grad school."],
    },
}

# Pairs that are easy to mix up; retrieval's 1-hop walk brings in both sides.
CONFUSABLE = [
    ("overgeneralization", "all-or-nothing thinking"),
    ("overgeneralization", "labeling"),
    ("overgeneralization", "fortune-telling"),
    ("mind reading", "fortune-telling"),
    ("magnification", "fortune-telling"),
    ("magnification", "mental filter"),
    ("mental filter", "all-or-nothing thinking"),
    ("should statements", "all-or-nothing thinking"),
    ("personalization", "mind reading"),
    ("emotional reasoning", "labeling"),
]

PRIMARY_INFO = {
    "helpless": {
        "definition": "Core beliefs about being incompetent, weak, trapped or not in control.",
        "examples": ["No matter what I do, I can't change anything."],
    },
    "unlovable": {
        "definition": "Core beliefs about being unable to get or keep love and closeness from others.",
        "examples": ["Nobody ever calls me back. People don't want me around."],
    },
    "worthless": {
        "definition": "Core beliefs about being bad, immoral, a waste, or not deserving to exist.",
        "examples": ["I'm a waste of space; everyone would be better off without me."],
    },
}

FINE_INFO = {
    "I am incompetent": {
        "definition": "Believing one lacks the ability to do things well.",
        "cues": ["can't do anything right", "not smart enough", "not good enough", "incompetent",
                 "not capable", "can't do it", "i'm useless at"],
        "examples": ["I'm not smart enough for this job."],
    },
    "I am helpless": {
        "definition": "Believing one cannot cope or change one's situation.",
        "cues": ["helpless", "nothing i can do", "can't cope", "can't handle", "don't know what to do",
                 "can't do anything about"],
        "examples": ["There's nothing I can do to make things better."],
    },
    "I am powerless, weak, vulnerable": {
        "definition": "Believing one is weak and easily hurt, without power to protect oneself.",
        "cues": ["powerless", "weak", "vulnerable", "defenseless", "can't protect myself",
                 "at their mercy", "can't stand up for myself"],
        "examples": ["I'm too weak to stand up to him."],
    },
    "I am a victim": {
        "definition": "Believing one is repeatedly harmed or treated unfairly by others or by life.",
        "cues": ["victim", "always happens to me", "why me", "treated unfairly", "taken advantage of",
                 "they did this to me", "used me"],
        "examples": ["Why does this always happen to me? People just use me."],
    },
    "I am needy": {
        "definition": "Believing one cannot manage without others' constant support or attention.",
        "cues": ["needy", "can't be alone", "need someone", "depend on", "can't live without",
                 "clingy", "too much for"],
        "examples": ["I can't get through a day without him reassuring me."],
    },
    "I am trapped": {
        "definition": "Believing one is stuck in a situation with no way out.",
        "cues": ["trapped", "stuck", "no way out", "no escape", "can't leave", "no choice",
                 "no options"],
        "examples": ["I'm stuck in this job and there's no way out."],
    },
    "I am out of control": {
        "definition": "Believing one cannot control one's own feelings, actions or life.",
        "cues": ["out of control", "lose control", "losing control", "can't control",
                 "can't stop myself", "falling apart"],
        "examples": ["My emotions are out of control and I can't stop myself."],
    },
    "I am a failure, loser": {
        "definition": "Believing one fails at what matters and falls short of others.",
        "cues": ["failure", "loser", "i failed", "i fail", "never succeed", "let everyone down",
                 "let my family down"],
        "examples": ["Everyone my age has a career; I'm a total loser."],
    },
    "I am defective": {
        "definition": "Believing something is fundamentally wrong or broken inside oneself.",
        "cues": ["defective", "broken", "something wrong with me", "damaged", "not normal",
                 "flawed", "abnormal", "messed up"],
        "examples": ["There's something wrong with me that other people don't have."],
    },
    "I am unlovable": {
        "definition": "Believing one cannot be loved by others.",
        "cues": ["unlovable", "nobody loves me", "no one loves me", "nobody cares", "no one cares",
                 "don't deserve love", "can't be loved", "doesn't love me"],
        "examples": ["Nobody could ever really love me."],
    },
    "I am unattractive": {
        "definition": "Believing one is physically or socially unappealing to others.",
        "cues": ["unattractive", "ugly", "fat", "not attractive", "hideous", "disgusting",
                 "not pretty", "not handsome"],
        "examples": ["I'm too ugly for anyone to be interested in me."],
    },
    "I am undesirable, unwanted": {
        "definition": "Believing others do not want one around or do not choose one.",
        "cues": ["unwanted", "undesirable", "nobody wants me", "no one wants me", "not wanted",
                 "left out", "don't fit in", "don't want me"],
        "examples": ["They made plans without me again; nobody wants me there."],
    },
    "I am bound to be rejected": {
        "definition": "Believing others will inevitably turn one away.",
        "cues": ["reject", "rejected", "rejection", "turn me down", "won't like me",
                 "say no to me"],
        "examples": ["If I ask her out she'll reject me, like everyone does."],
    },
    "I am bound to be abandoned": {
        "definition": "Believing people close to one will inevitably leave.",
        "cues": ["abandon", "abandoned", "leave me", "will leave", "left me", "walk away",
                 "cheat on me"],
        "examples": ["Sooner or later he'll leave me, just like everyone else did."],
    },
    "I am bound to be alone": {
        "definition": "Believing one will end up alone and isolated.",
        "cues": ["alone", "lonely", "die alone", "end up alone", "no friends", "by myself",
                 "isolated", "on my own"],
        "examples": ["I'm going to end up alone for the rest of my life."],
    },
    "I am worthless, waste": {
        "definition": "Believing one has no value and is a burden or a waste.",
        "cues": ["worthless", "waste", "useless", "a burden", "don't matter", "no value",
                 "waste of space", "good for nothing"],
        "examples": ["I'm a waste of space and a burden on my family."],
    },
    "I am immoral": {
        "definition": "Believing one is morally bad because of what one has done or thought.",
        "cues": ["immoral", "sinful", "sin", "guilty", "ashamed", "bad person", "betrayed",
                 "lied", "cheated", "wrong of me"],
        "examples": ["I lied to him, which makes me a bad person."],
    },
    "I am bad - dangerous, toxic, evil": {
        "definition": "Believing one is harmful to others or evil at the core.",
        "cues": ["evil", "toxic", "dangerous", "monster", "poison", "hurt everyone",
                 "ruin everything", "destroy everything"],
        "examples": ["I'm toxic; I ruin everyone I get close to."],
    },
    "I don’t deserve to live": {
        "definition": "Believing one should not be alive or that others would be better off without one.",
        "cues": ["don't deserve to live", "kill myself", "suicide", "end my life", "better off dead",
                 "better off without me", "want to die", "no reason to live"],
        "examples": ["Everyone would be better off if I weren't here."],
    },
}

# Extra first-person example thoughts: more anchors for the embedding match to hit paraphrases.
MORE_EXAMPLES = {
    "all-or-nothing thinking": ["If I don't get an A, I've failed the whole course.",
                                "Either I do it perfectly or there's no point doing it at all.",
                                "One bad argument means our relationship is ruined."],
    "overgeneralization": ["My friend cancelled again; people always let me down.",
                           "Every time I try to change, I fail.",
                           "This kind of thing happens to me all the time."],
    "mental filter": ["The party was fun, but I keep replaying the awkward thing I said.",
                      "Lots of people liked my post, but one mean comment ruined my day.",
                      "I only remember the parts of the date that went wrong."],
    "should statements": ["I shouldn't still feel this sad after all this time.",
                          "My partner ought to know what I need without me saying it.",
                          "I must never let anyone see me struggle."],
    "labeling": ["I'm just a lazy person.",
                 "He forgot to call; he's a selfish jerk.",
                 "I got nervous in the interview because I'm a coward."],
    "personalization": ["My friend seems upset, so I must have done something wrong.",
                        "The team lost because I missed one pass.",
                        "My parents divorced because of me."],
    "magnification": ["If I miss this deadline, my whole career is over.",
                      "Getting a B would be a catastrophe.",
                      "My small mistake at work is unforgivable."],
    "emotional reasoning": ["I feel anxious about flying, so it must be dangerous.",
                            "I feel guilty, so I must have done something bad.",
                            "I feel hopeless, so things really are hopeless."],
    "mind reading": ["My boss frowned in the meeting; he thinks my work is bad.",
                     "People at the party could tell I didn't belong.",
                     "My friends only invite me because they feel sorry for me."],
    "fortune-telling": ["If I go to the interview, I'll just embarrass myself.",
                        "This relationship is going to end badly like the others.",
                        "I know I'll feel awful at the party, so why go?"],
    "I am incompetent": ["I can't manage even simple tasks at work.",
                         "Everyone else understands this, but I just can't figure it out.",
                         "I'm not capable of running my own life."],
    "I am helpless": ["There's nothing I can do; I just have to accept it.",
                      "I don't know how to fix any of this.",
                      "Whatever I try, nothing changes."],
    "I am powerless, weak, vulnerable": ["I can't say no to people; I just give in.",
                                         "Anyone could hurt me and I couldn't stop them.",
                                         "I'm too fragile to deal with conflict."],
    "I am a victim": ["People always take advantage of my kindness.",
                      "Life keeps dealing me a bad hand.",
                      "Everyone treats me unfairly and I never deserved it."],
    "I am needy": ["I need constant reassurance that she still cares.",
                   "I fall apart when my friends don't text back.",
                   "I can't make a decision without asking someone first."],
    "I am trapped": ["I can't leave this marriage; I have nowhere to go.",
                     "I'm stuck living with my parents with no way out.",
                     "There's no escape from this debt."],
    "I am out of control": ["When I get angry I can't stop myself from yelling.",
                            "My eating is completely out of my control.",
                            "I feel like I'm losing my grip on everything."],
    "I am a failure, loser": ["I've failed at every job I've ever had.",
                              "Compared to my friends, I'm a loser.",
                              "I let my parents down by dropping out."],
    "I am defective": ["I'm broken in a way that can't be fixed.",
                       "Something is fundamentally wrong with me.",
                       "I'm not normal like other people."],
    "I am unlovable": ["If people really knew me, they wouldn't love me.",
                       "I'm not the kind of person anyone falls in love with.",
                       "My parents never loved me, so no one will."],
    "I am unattractive": ["No one would want to date someone who looks like me.",
                          "I hate how I look in every photo.",
                          "I'm too fat to be attractive to anyone."],
    "I am undesirable, unwanted": ["My friends don't really want me around.",
                                   "I'm always the last one picked.",
                                   "People only tolerate me."],
    "I am bound to be rejected": ["If I share my feelings, she'll turn me down.",
                                  "Whenever I apply for something, I expect to be rejected.",
                                  "People will push me away once they get to know me."],
    "I am bound to be abandoned": ["Everyone I love eventually leaves me.",
                                   "I'm scared my partner will leave me for someone better.",
                                   "My friends will drift away and forget about me."],
    "I am bound to be alone": ["I'll never find a partner and I'll die alone.",
                               "I have no one to talk to.",
                               "I'm going to spend my life on my own."],
    "I am worthless, waste": ["I contribute nothing to anyone.",
                              "My life is a waste.",
                              "I'm a burden to everyone around me."],
    "I am immoral": ["I cheated on my partner, so I'm a terrible person.",
                     "I feel so guilty for what I did; I'm a bad person.",
                     "Good people don't have the thoughts I have."],
    "I am bad - dangerous, toxic, evil": ["I'm poison to everyone I get close to.",
                                          "I'm a danger to the people around me.",
                                          "There's something evil inside me."],
    "I don’t deserve to live": ["I don't deserve to be alive after what I've done.",
                                "The world would be better without me.",
                                "I'm not worth keeping alive."],
}

# PHQ-9 items (Kroenke et al., 2001), paraphrased.
SYMPTOM_INFO = {
    "phq1": {"definition": "Little interest or pleasure in doing things.",
             "cues": ["no interest", "don't enjoy", "lost interest", "nothing is fun", "no pleasure"]},
    "phq2": {"definition": "Feeling down, depressed, or hopeless.",
             "cues": ["depressed", "hopeless", "feel down", "so sad", "empty inside"]},
    "phq3": {"definition": "Trouble falling or staying asleep, or sleeping too much.",
             "cues": ["can't sleep", "insomnia", "sleep all day", "awake all night", "oversleep"]},
    "phq4": {"definition": "Feeling tired or having little energy.",
             "cues": ["tired", "exhausted", "no energy", "drained", "fatigue"]},
    "phq5": {"definition": "Poor appetite or overeating.",
             "cues": ["no appetite", "not eating", "overeating", "binge", "can't eat"]},
    "phq6": {"definition": "Feeling bad about yourself, or that you are a failure or have let yourself or your family down.",
             "cues": ["hate myself", "let my family down", "let everyone down", "disappointment"]},
    "phq7": {"definition": "Trouble concentrating on things such as reading or watching television.",
             "cues": ["can't concentrate", "can't focus", "mind wanders", "distracted"]},
    "phq8": {"definition": "Moving or speaking noticeably slowly, or being unusually fidgety or restless.",
             "cues": ["restless", "can't sit still", "slowed down", "fidgety"]},
    "phq9": {"definition": "Thoughts of being better off dead or of hurting yourself.",
             "cues": ["better off dead", "kill myself", "hurt myself", "want to die", "suicide"]},
}

# Only links that follow directly from the PHQ-9 wording or Beck's cognitive triad.
ASSOCIATED = [
    ("I am a failure, loser", "phq6"),
    ("I am worthless, waste", "phq6"),
    ("I am incompetent", "phq6"),
    ("I am defective", "phq6"),
    ("I am helpless", "phq2"),
    ("I am trapped", "phq2"),
    ("fortune-telling", "phq2"),
    ("I don’t deserve to live", "phq9"),
]


def add_cues(g, target, cues):
    for cue in cues:
        g.add_node(f"cue:{cue}", type="cue", text=cue)
        g.add_edge(f"cue:{cue}", target, rel="signals")


def build_graph():
    g = nx.DiGraph()

    for d, info in DISTORTION_INFO.items():
        g.add_node(d, type="distortion", definition=info["definition"],
                   examples=info["examples"] + MORE_EXAMPLES.get(d, []))
        add_cues(g, d, info["cues"])
    for a, b in CONFUSABLE:
        g.add_edge(a, b, rel="confusable_with")
        g.add_edge(b, a, rel="confusable_with")

    for p, info in PRIMARY_INFO.items():
        g.add_node(p, type="primary_belief", definition=info["definition"], examples=info["examples"])
    for f, info in FINE_INFO.items():
        g.add_node(f, type="fine_belief", definition=info["definition"],
                   examples=info["examples"] + MORE_EXAMPLES.get(f, []))
        add_cues(g, f, info["cues"])
        g.add_edge(f, PARENT[f], rel="child_of")

    for s, info in SYMPTOM_INFO.items():
        g.add_node(s, type="symptom", definition=info["definition"])
        add_cues(g, s, info["cues"])
    for src, s in ASSOCIATED:
        g.add_edge(src, s, rel="associated_with")

    return g


def validate(g):
    """Fail loudly on typos: networkx silently creates a bare node for an unknown edge end."""
    for label in DISTORTIONS + PRIMARY + FINE:
        assert label in g, f"missing node: {label!r}"
    for n, data in g.nodes(data=True):
        assert "type" in data, f"node with no type (typo in an edge?): {n!r}"
    for f in FINE:
        parents = [v for v in g.successors(f) if g.edges[f, v]["rel"] == "child_of"]
        assert parents == [PARENT[f]], f"{f!r} has parents {parents}"
    for u, v, data in g.edges(data=True):
        if data["rel"] == "confusable_with":
            assert g.nodes[u]["type"] == g.nodes[v]["type"] == "distortion", (u, v)
    for n in DISTORTIONS + FINE:
        n_cues = sum(g.nodes[u]["type"] == "cue" for u in g.predecessors(n))
        assert n_cues >= 5, f"{n!r} has only {n_cues} cues"
        assert len(g.nodes[n]["examples"]) >= 4, f"{n!r} has only {len(g.nodes[n]['examples'])} examples"
    assert set(MORE_EXAMPLES) <= set(DISTORTIONS + FINE), set(MORE_EXAMPLES) - set(DISTORTIONS + FINE)


def normalize(text):
    return text.lower().replace("’", "'")


def cue_hits(g, text):
    """Retrieval step 1: {node: [matched cues]} for every cue found as whole words in text."""
    text = normalize(text)
    hits = {}
    for n, data in g.nodes(data=True):
        if data["type"] == "cue" and re.search(rf"\b{re.escape(data['text'])}\b", text):
            for target in g.successors(n):
                hits.setdefault(target, []).append(data["text"])
    return hits


def predict_labels(g, text, task):
    """Keyword-rule labels for one item; primary beliefs come from fine hits via child_of."""
    hits = cue_hits(g, text)
    if task == "primary":
        return sorted({PARENT[f] for f in hits if f in PARENT})
    labels = TASKS[task][2]
    return [l for l in labels if l in hits]


if __name__ == "__main__":
    from metrics import weighted_f1

    g = build_graph()
    validate(g)
    print("nodes:", dict(Counter(d["type"] for _, d in g.nodes(data=True))))
    print("edges:", dict(Counter(d["rel"] for *_, d in g.edges(data=True))))

    print("\nCue coverage on the SEED split (never the test split):")
    for task, (_, _, labels) in TASKS.items():
        items = load(task, "seed")
        preds = [predict_labels(g, it["text"], task) for it in items]
        gold = sum(len(it["labels"]) for it in items)
        found = sum(len(set(p) & set(it["labels"])) for p, it in zip(preds, items))
        y = to_multi_hot([it["labels"] for it in items], labels)
        p = to_multi_hot(preds, labels)
        print(f"  {task:12s} gold labels hit {found}/{gold} ({100 * found / gold:.0f}%)  "
              f"avg predicted {sum(map(len, preds)) / len(preds):.1f}  weighted F1 {weighted_f1(y, p):.1f}")
