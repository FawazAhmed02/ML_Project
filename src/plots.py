"""Shared matplotlib figures (notebook + app), one visual system.

Colour jobs:
  * polarity (raises vs lowers P(denied)) -> diverging pair red / blue
  * identity (models, methods)            -> categorical slots in fixed order
"""
import matplotlib.pyplot as plt
import numpy as np

from src.config import DISPLAY
from src.explain import format_value

INK, INK_2, GRID, SURFACE = "#191919", "#666666", "#e7e7e7", "#ffffff"
RAISES, LOWERS, NEUTRAL = "#ec4647", "#257de0", "#efefef"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MODEL_COLORS = dict(zip(["logistic_regression", "random_forest", "xgboost", "ft_transformer"], SERIES))
METHOD_COLORS = {"SHAP": SERIES[0], "LIME": SERIES[1]}


def style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": INK_2, "axes.titlecolor": INK,
        "axes.titlesize": 12, "axes.titleweight": "bold", "axes.labelsize": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "xtick.color": INK_2, "ytick.color": INK_2, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "legend.frameon": False, "legend.fontsize": 9, "font.size": 10,
        "text.color": INK, "savefig.bbox": "tight", "figure.dpi": 110,
    })


style()


def _bar_label(ax, x, y, text, right=True):
    ax.text(x, y, text, va="center", ha="left" if right else "right", fontsize=8.5, color=INK,
            clip_on=False)


def shap_waterfall(result: dict, max_display: int = 10, ax=None):
    """Waterfall from the baseline E[f(X)] to f(x), probability scale."""
    phi, vals = result["shap"]["values"], result["values"]
    base, fx = result["shap"]["base_value"], result["proba_denied"]
    order = sorted(phi, key=lambda f: -abs(phi[f]))
    top, rest = order[:max_display - 1], order[max_display - 1:]
    items = [(f"{DISPLAY[f]} = {format_value(f, vals[f])}", phi[f]) for f in top]
    if rest:
        items.append((f"{len(rest)} other features", float(sum(phi[f] for f in rest))))

    n = len(items)
    ax = ax or plt.subplots(figsize=(8.5, 0.42 * n + 1.6))[1]
    cum = base
    span = max(abs(v) for _, v in items) or 1e-3
    for i, (label, v) in reversed(list(enumerate(items))):  # bottom row first
        y = n - 1 - i
        left = cum if v >= 0 else cum + v
        ax.barh(y, abs(v), left=left, height=0.62, color=RAISES if v >= 0 else LOWERS,
                edgecolor=SURFACE, linewidth=2)
        end = cum + v
        _bar_label(ax, max(cum, end) + span * 0.02, y, f"{v * 100:+.1f} pts")
        cum = end
    ax.set_yticks(range(n), [lab for lab, _ in reversed(items)])
    ax.axvline(base, color=INK_2, lw=1, ls="--")
    ax.axvline(fx, color=INK, lw=1)
    ax.set_xlabel("Probability of denial")
    ax.set_title(f"SHAP: from baseline {base:.1%} to prediction {fx:.1%}", loc="left")
    ax.grid(axis="y", visible=False)
    lo, hi = ax.get_xlim()
    ax.set_xlim(lo, hi + (hi - lo) * 0.12)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=RAISES), plt.Rectangle((0, 0), 1, 1, color=LOWERS)],
              labels=["raises denial risk", "lowers denial risk"], loc="lower right")
    return ax


def lime_bars(result: dict, ax=None):
    """LIME local surrogate weights (rules as LIME phrases them)."""
    rules = sorted(result["lime"]["rules"], key=lambda r: abs(r[1]))
    ax = ax or plt.subplots(figsize=(8.5, 0.42 * len(rules) + 1.6))[1]
    span = max(abs(w) for _, w in rules) or 1e-3
    for y, (rule, w) in enumerate(rules):
        ax.barh(y, w, height=0.62, color=RAISES if w >= 0 else LOWERS, edgecolor=SURFACE, linewidth=2)
        _bar_label(ax, w + (span * 0.02 if w >= 0 else -span * 0.02), y, f"{w:+.3f}", right=w >= 0)
    ax.set_yticks(range(len(rules)), [r for r, _ in rules])
    ax.axvline(0, color=INK_2, lw=1)
    lo, hi = ax.get_xlim()
    pad = (hi - lo) * 0.15
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_xlabel("Weight in local linear surrogate (probability units)")
    ax.set_title(f"LIME: local fidelity R² = {result['lime']['fidelity_r2']:.2f}", loc="left")
    ax.grid(axis="y", visible=False)
    return ax


def method_comparison(result: dict, k: int = 8, ax=None):
    """Signed, normalised importance of SHAP vs LIME on the same features."""
    phi, w = result["shap"]["values"], result["lime"]["weights"]
    feats = sorted(set(sorted(phi, key=lambda f: -abs(phi[f]))[:k]) | set(w),
                   key=lambda f: abs(phi[f]))
    s_norm = np.array([phi[f] for f in feats]) / (sum(abs(v) for v in phi.values()) or 1)
    l_norm = np.array([w.get(f, 0.0) for f in feats]) / (sum(abs(v) for v in w.values()) or 1)
    y = np.arange(len(feats))
    ax = ax or plt.subplots(figsize=(8.5, 0.45 * len(feats) + 1.6))[1]
    ax.barh(y + 0.2, s_norm, height=0.38, color=METHOD_COLORS["SHAP"], label="SHAP", edgecolor=SURFACE)
    ax.barh(y - 0.2, l_norm, height=0.38, color=METHOD_COLORS["LIME"], label="LIME", edgecolor=SURFACE)
    ax.set_yticks(y, [DISPLAY[f] for f in feats])
    ax.axvline(0, color=INK_2, lw=1)
    ax.set_xlabel("Share of total |importance| (sign = direction)")
    ag = result["agreement"]
    dirn = "n/a" if ag["directional_agreement"] is None else f"{ag['directional_agreement']:.0%}"
    ax.set_title(f"SHAP vs LIME: top-3 agreement {ag['top3_agreement']:.0%}, direction {dirn}", loc="left")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    return ax
