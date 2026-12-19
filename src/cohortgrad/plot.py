"""Figures for the README and the demo — minimal, white-ground, one accent colour."""
from __future__ import annotations

import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

INK = "#12161C"
BODY = "#2D343E"
MUTED = "#6B7380"
HAIR = "#D9DDE3"
SOFT = "#F3F5F8"
COBALT = "#1B4BE0"
AMBER = "#B45309"

plt.rcParams.update({
    "font.family": ["Avenir Next", "Helvetica Neue", "DejaVu Sans"],
    "font.size": 10.5,
    "axes.edgecolor": HAIR,
    "axes.labelcolor": BODY,
    "axes.titlecolor": INK,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "legend.frameon": False,
})


def _save(fig, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def plot_km(km_list, path, title="Kaplan–Meier: subgroup vs. complement", label1="Subgroup", label0="Complement"):
    """km_list: list of (KMResult_sub, KMResult_comp)."""
    fig, axes = plt.subplots(1, len(km_list), figsize=(6.4 * len(km_list), 3.9), squeeze=False)
    for ax, (k1, k0) in zip(axes[0], km_list):
        for km, col, lab in ((k1, AMBER, label1), (k0, COBALT, label0)):
            ax.step(km.times, km.survival * 100, where="post", color=col, lw=2.2, label=f"{lab} (n={km.n}, d={km.n_events})")
        ax.set_ylim(0, 103)
        ax.set_xlabel("Months from treatment start")
        ax.set_ylabel("Overall survival (%)")
        ax.legend(loc="upper right", fontsize=9)
        ax.grid(axis="y", color=HAIR, lw=0.6, alpha=0.7)
        ax.set_axisbelow(True)
    if len(km_list) == 1:
        axes[0][0].set_title(title)
    else:
        for ax, t in zip(axes[0], title if isinstance(title, (list, tuple)) else [title] * len(km_list)):
            ax.set_title(t)
    _save(fig, path)


def plot_reward_parts(breakdowns, names, path, title="Where the reward comes from"):
    """Stacked horizontal bars of the reward components for a few attempts."""
    fig, ax = plt.subplots(figsize=(7.2, 0.52 * len(breakdowns) + 1.3))
    y = np.arange(len(breakdowns))
    # recover the components from the breakdown definition, in reward units
    from .reward import RewardWeights
    w = RewardWeights()
    core = [b.C * (0.65 + 0.35 * b.B) for b in breakdowns]
    parts = [("stat × balance", [w.max_reward * w.w_stat * c for c in core], COBALT),
             ("KM separation", [w.max_reward * w.w_sep * b.A for b in breakdowns], "#5B7BE8"),
             ("specificity", [w.max_reward * w.w_spec * b.D for b in breakdowns], AMBER)]
    left = np.zeros(len(breakdowns))
    for lab, vals, col in parts:
        vals = np.array(vals)
        ax.barh(y, vals, left=left, color=col, height=0.62, label=lab)
        left += vals
    for yi, b, tot in zip(y, breakdowns, left):
        txt = "0  · gate failed" if b.gate == 0 else f"{tot:.2f}"
        ax.text(tot + 0.08, yi, txt, va="center", fontsize=9, color=BODY)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 10.4)
    ax.set_xlabel("Reward  R(H)  ∈ [0, 10]")
    ax.set_title(title)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.42), ncol=3, fontsize=9)
    ax.grid(axis="x", color=HAIR, lw=0.6, alpha=0.7)
    ax.set_axisbelow(True)
    _save(fig, path)


def plot_curve(xs, ys_list, labels, colors, path, xlabel, ylabel, title, hline=None, hlabel=None, logy=False):
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    for ys, lab, col in zip(ys_list, labels, colors):
        ax.plot(xs, ys, color=col, lw=2.2, label=lab)
    if hline is not None:
        ax.axhline(hline, color=MUTED, lw=1.0, ls=(0, (4, 3)))
        if hlabel:
            ax.text(xs[-1], hline, hlabel, ha="right", va="bottom", fontsize=9, color=MUTED)
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(fontsize=9.5)
    ax.grid(axis="y", color=HAIR, lw=0.6, alpha=0.7)
    ax.set_axisbelow(True)
    _save(fig, path)


def plot_search_space(path):
    """Toy analogue of a combinatorics curve: candidate rules vs. number of features, by depth."""
    rng = np.random.default_rng(0)
    m = 60  # candidate primitives (binary flips + thresholds)
    ns = np.arange(1, m + 1)
    from math import comb
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    cols = ["#9DB4F5", "#5B7BE8", COBALT, "#0F2E8C"]
    for k, col in zip((1, 2, 3, 4), cols):
        y = [comb(int(n), k) * (2 ** k) for n in ns]   # each primitive can be positive or negative
        ax.plot(ns, y, color=col, lw=2.0, label=f"≤ {k} conditions")
    ax.set_yscale("log")
    ax.set_xlabel("Primitive conditions available (binary flips + thresholds)")
    ax.set_ylabel("Candidate hypotheses (log scale)")
    ax.set_title("The search space grows combinatorially with depth")
    ax.legend(fontsize=9.5)
    ax.grid(axis="y", color=HAIR, lw=0.6, alpha=0.7)
    ax.set_axisbelow(True)
    _save(fig, path)
