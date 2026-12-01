"""Figures for the report, from the files in results/ (and runs/proposal for the learning curves).

Each figure is drawn at the size it is printed, with the paper's font (Times), so LaTeX includes it without
scaling. Two layouts:
  ieee     IEEE two-column paper: one column = 3.5 in, full page width = 7.16 in   -> results/figures/
  neurips  NeurIPS single-column paper: text width = 5.5 in; "narrow" figures 4.2 in -> results/figures/neurips/
Vector PDF for the paper, PNG for quick viewing.

    .venv/bin/python make_figures.py --style neurips
"""
import argparse
import json
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

OUT = Path("results/figures")
COL, PAGE = 3.5, 7.16  # narrow and wide figure widths, inches (IEEE defaults; main() switches for NeurIPS)
NEURIPS = False
# Categorical slots in fixed order (validated reference palette), text and grid tokens.
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, MUTED, GRID = "#111111", "#444444", "#8a8984", "#e6e5e1"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral"], "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.titlesize": 8, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "axes.edgecolor": INK2, "axes.linewidth": 0.6, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "lines.linewidth": 1.3, "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
RNG = np.random.default_rng(0)


def ci(v):
    v = np.asarray(v, float)
    return np.percentile(RNG.choice(v, (5000, len(v))).mean(1), [2.5, 97.5])


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300)
    plt.close(fig)


def gamma_reversal():
    d = json.loads(Path("results/diagnosis/open_loop.json").read_text())
    ol = {g: [r["final"] for r in d["runs"] if r["variant"] == "fix_inputs" and r["gamma"] == g] for g in (0.98, 0.0)}
    runs = json.loads(Path("results/proposal/runs_final.json").read_text())
    cl = {g: [r["final"]["eval_return"] for r in runs if r["group"] == "main"
              and r["run"].startswith(f"hybrid_td3_g{g}_s")] for g in (0.98, 0.0)}
    base = json.loads(Path("results/proposal/baselines_main.json").read_text())[0]["table"]
    fig, axes = plt.subplots(1, 2, figsize=(COL, 2.1 if NEURIPS else 1.85))
    for ax, data, title, ref, ref_label, top in (
            (axes[0], ol, "(a) Open loop (capstone)", d["heuristics"]["proportional"]["mean"], "proportional\nrule 535", 760),
            (axes[1], cl, "(b) Closed loop (ours)", base["triage:late"]["return"], "best rule 1153", 1400)):
        vals = [np.mean(data[0.98]), np.mean(data[0.0])]
        errs = [ci(data[0.98]), ci(data[0.0])]
        x = np.arange(2)
        ax.bar(x, vals, width=0.55, color=[C[0], C[1]])
        ax.errorbar(x, vals, yerr=[[v - e[0] for v, e in zip(vals, errs)], [e[1] - v for v, e in zip(vals, errs)]],
                    fmt="none", ecolor=INK, elinewidth=0.8, capsize=2)
        for xi, v in zip(x, vals):  # values inside the bars, clear of the reference line
            ax.text(xi, v - top * 0.1, f"{v:.0f}", ha="center", va="top", fontsize=7.5, color="white", weight="bold")
        ax.axhline(ref, color=INK2, linestyle="--", linewidth=0.8)
        left = ax is axes[0]  # (a): text above the lower left bar; (b): above the lower right bar
        ax.text(-0.45 if left else 1.45, ref + top * 0.02, ref_label, ha="left" if left else "right", va="bottom",
                fontsize=7, color=INK2, linespacing=1.0)
        ax.set_xticks(x, [r"$\gamma=0.98$", r"$\gamma=0$"])
        ax.set_xlim(-0.5, 1.5)
        ax.set_ylim(0, top)
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("discounted return")
    fig.tight_layout(w_pad=1.0)
    save(fig, "gamma_reversal")


def learning_curves():
    runs = json.loads(Path("results/proposal/runs_final.json").read_text())
    base = json.loads(Path("results/proposal/baselines_main.json").read_text())[0]["table"]
    series = [("hybrid_td3_g0.98", "hybrid TD3"), ("hybrid_ppo_g0.98", "hybrid PPO"), ("hybrid_sac_g0.98", "hybrid SAC"),
              ("full_td3_g0.98", "full TD3"), ("full_ppo_g0.98", "full PPO"), ("full_ddpg_g0.98", "full DDPG (fixed)"),
              ("full_ddpg_capstone_g0.98", "capstone DDPG")]
    fig, ax = plt.subplots(figsize=(PAGE, 3.0 if NEURIPS else 2.35))
    for i, (name, label) in enumerate(series):
        c = np.array([r["curve"] for r in runs if r["group"] == "main" and r["run"].startswith(name + "_s")])
        x = np.arange(c.shape[1]) * 100
        m = c.mean(0)
        se = c.std(0, ddof=1) / np.sqrt(len(c))
        ax.fill_between(x, m - 1.96 * se, m + 1.96 * se, color=C[i], alpha=0.14, linewidth=0)
        ax.plot(x, m, color=C[i], label=label, linestyle="-" if name.startswith("hybrid") else (0, (4, 1.5)))
    for key, label, style in (("oracle:late", "oracle:late", ":"), ("triage:late", "best rule (triage:late)", "--")):
        y = base[key]["return"]
        ax.axhline(y, color=INK2, linestyle=style, linewidth=0.9, label=f"{label}, {y:.0f}")
    ax.set_xlim(0, 1500)
    ax.set_ylim(560, 1230)
    ax.set_xlabel("training episode")
    ax.set_ylabel("discounted return\n(20 test episodes)")
    if NEURIPS:  # 5.5 in is too narrow for a legend at the side
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, handlelength=2.4, columnspacing=1.2)
    else:
        ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), handlelength=2.4)
    fig.tight_layout()
    save(fig, "learning_curves")


def sweeps():
    rows = json.loads(Path("results/proposal/rl_vs_baselines.json").read_text())
    policies = ["hybrid_td3_g0.98", "oraclesplit_td3_g0.98"]  # the second exists for main and arrival 6.5 only
    labels = {"hybrid_td3_g0.98": "hybrid TD3 (triage split)", "oraclesplit_td3_g0.98": "TD3 trained with the optimised split"}
    names = {"main (c_mig 0.5)": "main ($c_m$ 0.5, load 5)", "c_mig 0.2": "$c_m$ 0.2", "c_mig 1.0": "$c_m$ 1.0",
             "arrival 3.5": "load 3.5", "arrival 6.5": "load 6.5", "backhaul 0.05": "backhaul 0.05 s",
             "backhaul 0.2": "backhaul 0.2 s"}
    settings = list(dict.fromkeys(r["setting"] for r in rows))
    fig, axes = plt.subplots(1, 2, figsize=(PAGE, 2.6 if NEURIPS else 2.3), sharey=True)
    for ax, ref, title in ((axes[0], "best rule", "(a) RL $-$ best rule"), (axes[1], "oracle:late", "(b) RL $-$ oracle:late")):
        for j, p in enumerate(policies):
            for i, s in enumerate(settings):
                r = next((r for r in rows if r["setting"] == s and r["policy"] == p), None)
                if r is None:
                    continue
                k = f"vs {r['best_rule']}" if ref == "best rule" else "vs oracle:late"
                d, (lo, hi) = r[k]["diff"], r[k]["ci"]
                y = i + (j - 0.5) * 0.3
                ax.errorbar(d, y, xerr=[[d - lo], [hi - d]], fmt="o", color=C[j], markersize=3.5, elinewidth=1,
                            capsize=1.5, label=labels[p] if i in (0,) else None)
        ax.axvline(0, color=INK, linewidth=0.7)
        ax.set_title(title)
        ax.set_xlabel("difference in return (95% paired CI)" if NEURIPS else "difference in discounted return (95% paired CI)")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(settings)), [names.get(x, x) for x in settings])
    axes[0].invert_yaxis()
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=2, bbox_to_anchor=(0.6, 1.07 if NEURIPS else 1.06))
    fig.tight_layout()
    save(fig, "sweeps")


def grid_llm():
    d = json.loads(Path("results/llm_rl/llm_rl_10seeds.json").read_text())
    names = ["best rule (triage:edge)", "myopic oracle (oracle:edge)", "LLM policy alone"]
    short = {"TD3": "TD3", "TD3 + LLM shaping": "TD3 + LLM shaping", "TD3 anchored to the best rule": "TD3 anchored to rule",
             "TD3 anchored to the LLM policy": "TD3 anchored to LLM",
             "TD3 anchored to the LLM policy + shaping": "TD3 anchored to LLM + shaping"}
    labels = ["rule (triage:edge)", "oracle:edge", "LLM policy alone"] + [short.get(v["label"], v["label"]) for v in d["variants"]]
    vals = [np.mean(d["references"][n]) for n in names] + [v["mean"] for v in d["variants"]]
    errs = [None] * 3 + [ci(v["per_seed"]) for v in d["variants"]]
    order = np.argsort(vals)
    fig, ax = plt.subplots(figsize=(COL, 2.2 if NEURIPS else 2.0))
    for row, i in enumerate(order):
        is_ref = i < 3
        ax.barh(row, vals[i], height=0.62, color=MUTED if is_ref else C[0])
        if errs[i] is not None:
            ax.errorbar(vals[i], row, xerr=[[vals[i] - errs[i][0]], [errs[i][1] - vals[i]]], fmt="none", ecolor=INK,
                        elinewidth=0.8, capsize=1.5)
        right = errs[i][1] if errs[i] is not None else vals[i]
        ax.text(right + 1.5, row, f"{vals[i]:.0f}", va="center", fontsize=7)
    ax.set_yticks(range(len(order)), [labels[i] for i in order])
    ax.set_xlim(1190, 1300)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("discounted return (axis starts at 1190)")
    fig.tight_layout()
    save(fig, "grid_llm")


def behaviour():
    b = json.loads(Path("results/proposal/behaviour.json").read_text())
    bins = list(b["hybrid_td3_g0.98"]["migrated_tte_hist"])[:4]  # nothing migrates more than 2 slots early
    nice = ["> 1 slot\nafter", "0–1 slot\nafter", "0–1 slot\nbefore", "1–2 slots\nbefore"]
    fig, ax = plt.subplots(figsize=(COL, 2.1 if NEURIPS else 1.9))
    x = np.arange(len(bins))
    for j, (name, label) in enumerate((("hybrid_td3_g0.98", "hybrid TD3"), ("triage:late", "rule: late"),
                                       ("triage:edge", "rule: edge"))):
        v = [b[name]["migrated_tte_hist"][k] * 100 for k in bins]
        ax.bar(x + (j - 1) * 0.27, v, width=0.27, color=C[j], edgecolor="white", linewidth=0.5, label=label)
    ax.set_xticks(x, nice)
    ax.set_ylim(0, 105)
    ax.set_ylabel("% of migrations")
    ax.set_xlabel("migration time relative to the vehicle's zone crossing")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower left", ncol=3, bbox_to_anchor=(0, 1.0), columnspacing=1.0, handlelength=1.2, borderaxespad=0.2)
    fig.tight_layout()
    save(fig, "behaviour")


def grid_snapshot():
    """One slot of the 2D grid (seed 1000, slot 12, triage:edge), drawn with plot_grid.draw at column width."""
    from eval_baselines import make_policy
    from mec.grid import GridEnv
    from plot_grid import draw
    from train_td3 import parse_env
    warnings.filterwarnings("ignore")
    env, policy = GridEnv(**parse_env([], grid=True)), make_policy("triage:edge")
    env.reset(seed=1000)
    for _ in range(12):
        env.step(policy(env))
    fig, ax = plt.subplots(figsize=(COL, 3.4 if NEURIPS else 2.9))
    draw(env, ax)
    for t in ax.texts:  # zone names on a white patch so vehicles do not hide them
        t.set_fontsize(7.5)
        t.set_bbox(dict(facecolor="white", edgecolor="none", alpha=0.85, pad=0.6))
        t.set_zorder(5)
    for coll in ax.collections:  # smaller markers and lighter streets at column width
        if hasattr(coll, "get_sizes") and len(coll.get_sizes()):
            coll.set_sizes(coll.get_sizes() * 0.45)
    for line in ax.lines:
        line.set_linewidth(line.get_linewidth() * 0.6)
    ax.set_title("")
    ax.grid(False)
    ax.legend(loc="upper right", fontsize=6.5, markerscale=1.0, handletextpad=0.3, borderaxespad=0.2, frameon=False)
    fig.tight_layout()
    save(fig, "grid_snapshot")


def main():
    global OUT, COL, PAGE, NEURIPS
    ap = argparse.ArgumentParser()
    ap.add_argument("--style", choices=["ieee", "neurips"], default="ieee")
    if ap.parse_args().style == "neurips":
        OUT, COL, PAGE, NEURIPS = OUT / "neurips", 4.2, 5.5, True
    OUT.mkdir(parents=True, exist_ok=True)
    for f in (gamma_reversal, learning_curves, sweeps, grid_llm, behaviour, grid_snapshot):
        f()
        print("wrote", f.__name__)


if __name__ == "__main__":
    main()
