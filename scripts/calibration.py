"""Calibration and referral (report RQ2): is LAYA's P(yes) honest, and can it pick cases to refer?

Every yes/no decision (item x label, all three tasks pooled) counts once. ECE bins P(yes) into
10 equal-width bins and compares it with how often the answer really is yes. Two rescalings are
fitted per (run, mode) on the seed split by log loss and applied to test: temperature,
p -> sigmoid(logit(p) / T), and Platt scaling, p -> sigmoid(a * logit(p) + b). Temperature can only
sharpen or soften P(yes); Platt's b can also move it, which matters because LAYA says yes too often.

Referral: a case's margin is its smallest distance, in logit space, from any label's decision
threshold (seed-tuned, as in table2.py). Cases are referred to a clinician smallest margin first, and
weighted F1 is scored on the cases kept. Neither rescaling changes the decisions or this order,
since both are increasing maps applied to every label alike (thresholds move with them). The baseline refers the same number of cases at random.

Writes report/figures/reliability.pdf and report/figures/referral.pdf.

    .venv/bin/python scripts/calibration.py
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from cbt_data import TASKS, to_multi_hot
from metrics import ece, weighted_f1
from runs import read_probs, seed_threshold

FIGURES = ROOT / "report" / "figures"
RUNS = [("zeroshot", "none"), ("zeroshot", "criteria"), ("zeroshot", "full"),
        ("finetuned", "none"), ("finetuned", "criteria"), ("finetuned", "full")]
TEMPS = np.exp(np.linspace(np.log(0.05), np.log(20), 600))
KEEP = np.round(np.arange(1.0, 0.49, -0.05), 2)
EPS = 1e-6
# Reference palette slots 1-3 (dataviz skill), checked with validate_palette.js; markers carry identity too.
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
INK, MUTED = "#0b0b0b", "#898781"


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def scale(p, t):
    return 1 / (1 + np.exp(-logit(p) / t))


def pooled(run, split, mode):
    """All P(yes) and 0/1 answers for one run and split, every task's labels in a row."""
    ps, ys = [], []
    for task, (_, _, labels) in TASKS.items():
        probs, rows = read_probs(run, split, task, mode)
        ps.append(probs.ravel())
        ys.append(np.array(to_multi_hot([r["labels"] for r in rows], labels)).ravel())
    return np.concatenate(ps), np.concatenate(ys)


def fit_temperature(p, y):
    z = logit(p)
    nll = [np.mean(np.logaddexp(0, -z / t) * y + np.logaddexp(0, z / t) * (1 - y)) for t in TEMPS]
    return float(TEMPS[int(np.argmin(nll))])


def fit_platt(p, y):
    """(a, b) of sigmoid(a * logit(p) + b), by unregularised logistic regression on the logit."""
    m = LogisticRegression(C=1e6).fit(logit(p)[:, None], y)
    return float(m.coef_[0, 0]), float(m.intercept_[0])


def platt(p, ab):
    return 1 / (1 + np.exp(-(ab[0] * logit(p) + ab[1])))


def deciles(p, y, k=10):
    """Plot points: (mean P(yes), share yes) for k equal-count groups sorted by P(yes)."""
    groups = np.array_split(np.argsort(p, kind="stable"), k)
    return np.array([(p[g].mean(), y[g].mean()) for g in groups])


def referral_curve(run, mode, task, seed=0):
    """Weighted F1 on the cases kept, at each KEEP share: by confidence margin and at random."""
    labels = TASKS[task][2]
    probs, rows = read_probs(run, "test", task, mode)
    y = np.array(to_multi_hot([r["labels"] for r in rows], labels))
    t = seed_threshold(run, task, mode)
    pred = (probs >= t).astype(int)
    margin = np.abs(logit(probs) - logit(t)).min(axis=1)
    order = np.argsort(-margin, kind="stable")  # most confident first
    rng = np.random.default_rng(seed)
    by_margin, at_random = [], []
    for keep in KEEP:
        k = int(round(keep * len(y)))
        by_margin.append(weighted_f1(y[order[:k]], pred[order[:k]]))
        at_random.append(np.mean([weighted_f1(y[s], pred[s])
                                  for s in (rng.permutation(len(y))[:k] for _ in range(200))]))
    return np.array(by_margin), np.array(at_random)


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=INK, labelsize=8)
    ax.grid(color="#e6e5e0", linewidth=0.6)
    ax.set_axisbelow(True)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    print("Calibration over every yes/no decision on test (rescalings fitted on seed)")
    print(f"  {'run':9s} {'mode':9s} {'T':>5s} {'a':>5s} {'b':>6s}  {'ECE':>5s} {'ECE(T)':>6s} {'ECE(Platt)':>10s}"
          f"  {'mean P(yes)':>11s}  {'share yes':>9s}")
    fitted = {}
    for run, mode in RUNS:
        seed = pooled(run, "seed", mode)
        t, ab = fit_temperature(*seed), fit_platt(*seed)
        p, y = pooled(run, "test", mode)
        fitted[(run, mode)] = (t, ab, p, y)
        print(f"  {run:9s} {mode:9s} {t:5.2f} {ab[0]:5.2f} {ab[1]:6.2f}  {ece(p, y):5.3f} {ece(scale(p, t), y):6.3f}"
              f" {ece(platt(p, ab), y):10.3f}  {p.mean():11.3f}  {y.mean():9.3f}")

    # Reliability diagram: the main KG model before fine-tuning, after, and after temperature.
    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    style(ax)
    ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle=(0, (3, 3)), label="perfectly calibrated")
    t_ft, ab_ft, p_ft, y_ft = fitted[("finetuned", "criteria")]
    _, _, p_zs, y_zs = fitted[("zeroshot", "criteria")]
    curves = [("zero-shot", p_zs, y_zs, "o"), ("fine-tuned", p_ft, y_ft, "s"),
              ("fine-tuned + temperature", scale(p_ft, t_ft), y_ft, "^"),
              ("fine-tuned + Platt", platt(p_ft, ab_ft), y_ft, "D")]
    for (name, p, y, marker), color in zip(curves, COLORS):
        pts = deciles(p, y)
        ax.plot(pts[:, 0], pts[:, 1], color=color, linewidth=2, marker=marker, markersize=5,
                label=f"{name} (ECE {ece(p, y):.2f})")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Predicted P(yes)", fontsize=9, color=INK)
    ax.set_ylabel("Share of answers that are yes", fontsize=9, color=INK)
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGURES / "reliability.pdf")

    # Referral curve, one panel per task, for the fine-tuned KG-criteria model.
    print("\nReferral, fine-tuned + KG criteria: weighted F1 on the cases kept")
    print(f"  {'task':12s} " + " ".join(f"{int(k * 100):>5d}%" for k in KEEP))
    fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.6))
    for ax, task in zip(axes, TASKS):
        style(ax)
        by_margin, at_random = referral_curve("finetuned", "criteria", task)
        print(f"  {task:12s} " + " ".join(f"{v:6.1f}" for v in by_margin))
        print(f"  {'  random':12s} " + " ".join(f"{v:6.1f}" for v in at_random))
        x = 100 * (1 - KEEP)
        ax.plot(x, by_margin, color=COLORS[0], linewidth=2, marker="o", markersize=4, label="least confident first")
        ax.plot(x, at_random, color=MUTED, linewidth=1.5, linestyle=(0, (3, 3)), label="at random")
        ax.set_title({"distortions": "Distortions", "primary": "Primary beliefs", "fine": "Fine beliefs"}[task],
                     fontsize=9, color=INK)
        ax.set_xlabel("Cases referred (%)", fontsize=8, color=INK)
    axes[0].set_ylabel("Weighted F1 on kept cases", fontsize=8, color=INK)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, fontsize=8, frameon=False, loc="upper center", ncol=2)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(FIGURES / "referral.pdf")
    print(f"\nwrote {(FIGURES / 'reliability.pdf').relative_to(ROOT)}, {(FIGURES / 'referral.pdf').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
