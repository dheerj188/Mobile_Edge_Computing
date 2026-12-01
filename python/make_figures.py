"""Figures for the report, from the files in results/ (and runs/proposal for the learning curves).

    .venv/bin/python make_figures.py          # writes results/figures/*.png
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

OUT = Path("results/figures")
# Categorical slots in fixed order (validated reference palette), text and grid tokens.
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df", "#fcfcfb"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "font.size": 9,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titlesize": 10, "axes.titleweight": "bold", "legend.frameon": False,
    "lines.linewidth": 2, "axes.axisbelow": True,
})
RNG = np.random.default_rng(0)


def ci(v):
    v = np.asarray(v, float)
    return np.percentile(RNG.choice(v, (5000, len(v))).mean(1), [2.5, 97.5])


def bars(ax, labels, values, errs, colors):
    x = np.arange(len(labels))
    lo = [v - e[0] for v, e in zip(values, errs)]
    hi = [e[1] - v for v, e in zip(values, errs)]
    ax.bar(x, values, width=0.6, color=colors, edgecolor=SURFACE, linewidth=2)
    ax.errorbar(x, values, yerr=[lo, hi], fmt="none", ecolor=INK2, elinewidth=1, capsize=3)
    for xi, v in zip(x, values):
        ax.text(xi + 0.32, v, f"{v:.0f}", ha="left", va="center", color=INK, fontsize=8)
    ax.set_xticks(x, labels)
    ax.grid(axis="x", visible=False)


def reference(ax, y, label, style="--", va="center"):
    ax.axhline(y, color=MUTED, linestyle=style, linewidth=1.2)
    ax.text(ax.get_xlim()[1], y, f" {label} {y:.0f}", va=va, ha="left", color=INK2, fontsize=8)


def gamma_reversal():
    d = json.loads(Path("results/diagnosis/open_loop.json").read_text())
    ol = {g: [r["final"] for r in d["runs"] if r["variant"] == "fix_inputs" and r["gamma"] == g] for g in (0.98, 0.0)}
    runs = json.loads(Path("results/proposal/runs_final.json").read_text())
    cl = {g: [r["final"]["eval_return"] for r in runs if r["group"] == "main"
              and r["run"].startswith(f"hybrid_td3_g{g}_s")] for g in (0.98, 0.0)}
    base = json.loads(Path("results/proposal/baselines_main.json").read_text())[0]["table"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for ax, data, title, ref, ref_label in (
            (axes[0], ol, "Open loop (capstone benchmark)\nDDPG, standardised inputs", d["heuristics"]["proportional"]["mean"],
             "proportional rule"),
            (axes[1], cl, "Closed loop (this project)\nhybrid TD3", base["triage:late"]["return"], "best rule")):
        bars(ax, ["γ = 0.98", "γ = 0"], [np.mean(data[0.98]), np.mean(data[0.0])], [ci(data[0.98]), ci(data[0.0])],
             [C[0], C[1]])
        ax.set_title(title, loc="left")
        ax.set_xlim(-0.6, 1.6)
        reference(ax, ref, ref_label)
        ax.set_ylabel("discounted return, 20 test episodes")
    axes[0].set_ylim(0, 700)
    axes[1].set_ylim(0, 1350)
    fig.text(0.01, 0.015, "Bars: mean of 10 seeds, final policy; whiskers: 95% bootstrap CI over seeds.", color=INK2, fontsize=7.5)
    fig.tight_layout(rect=(0, 0.06, 0.93, 1))
    fig.savefig(OUT / "gamma_reversal.png", dpi=200)


def learning_curves():
    runs = json.loads(Path("results/proposal/runs_final.json").read_text())
    base = json.loads(Path("results/proposal/baselines_main.json").read_text())[0]["table"]
    series = [("hybrid_td3_g0.98", "hybrid TD3"), ("hybrid_ppo_g0.98", "hybrid PPO"), ("hybrid_sac_g0.98", "hybrid SAC"),
              ("full_td3_g0.98", "full TD3"), ("full_ppo_g0.98", "full PPO"), ("full_ddpg_g0.98", "full DDPG (fixed)"),
              ("full_ddpg_capstone_g0.98", "capstone DDPG")]
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    for i, (name, label) in enumerate(series):
        c = np.array([r["curve"] for r in runs if r["group"] == "main" and r["run"].startswith(name + "_s")])
        x = np.arange(c.shape[1]) * 100
        m = c.mean(0)
        se = c.std(0, ddof=1) / np.sqrt(len(c))
        ax.fill_between(x, m - 1.96 * se, m + 1.96 * se, color=C[i], alpha=0.15, linewidth=0)
        ax.plot(x, m, color=C[i], label=label)
    ax.set_xlim(0, 1500)
    for key, label, style, va in (("oracle:late", "oracle:late", ":", "bottom"), ("triage:late", "best rule (triage:late)", "--", "top")):
        reference(ax, base[key]["return"], label, style, va)
    ax.set_xlabel("training episode")
    ax.set_ylabel("discounted return, 20 test episodes")
    ax.set_title("Learning curves, corridor, γ = 0.98 (mean of 10 seeds, 95% CI)", loc="left")
    ax.legend(loc="lower right", ncol=2, fontsize=8)
    fig.tight_layout(rect=(0, 0, 0.9, 1))
    fig.savefig(OUT / "learning_curves.png", dpi=200)


def sweeps():
    rows = json.loads(Path("results/proposal/rl_vs_baselines.json").read_text())
    policies = ["hybrid_td3_g0.98", "oraclesplit_td3_g0.98"]  # the second exists for main and arrival 6.5 only
    settings = list(dict.fromkeys(r["setting"] for r in rows))
    LABELS = {"hybrid_td3_g0.98": "hybrid TD3 (triage split)", "oraclesplit_td3_g0.98": "TD3 trained with the optimised split"}
    labelled = {}
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4), sharey=True)
    for ax, ref, title in ((axes[0], "best rule", "RL − best rule"), (axes[1], "oracle:late", "RL − oracle:late")):
        for j, p in enumerate(policies):
            for i, s in enumerate(settings):
                r = next((r for r in rows if r["setting"] == s and r["policy"] == p), None)
                if r is None:
                    continue
                k = f"vs {r['best_rule']}" if ref == "best rule" else "vs oracle:late"
                d, (lo, hi) = r[k]["diff"], r[k]["ci"]
                y = i + (j - (len(policies) - 1) / 2) * 0.25
                ax.errorbar(d, y, xerr=[[d - lo], [hi - d]], fmt="o", color=C[j], markersize=5, elinewidth=1.5, capsize=2,
                            label=LABELS[p] if not labelled.get((ax, p)) else None)
                labelled[(ax, p)] = True
        ax.axvline(0, color=INK2, linewidth=1)
        ax.set_title(title, loc="left")
        ax.set_xlabel("difference in return (95% paired CI)")
        ax.grid(axis="y", visible=False)
    names = {"main (c_mig 0.5)": "main (c_m 0.5, load 5)", "c_mig 0.2": "c_m 0.2", "c_mig 1.0": "c_m 1.0", "arrival 3.5": "load 3.5",
             "arrival 6.5": "load 6.5", "backhaul 0.05": "backhaul 0.05 s", "backhaul 0.2": "backhaul 0.2 s"}
    axes[0].set_yticks(range(len(settings)), [names.get(x, x) for x in settings])
    axes[0].invert_yaxis()
    if len(policies) > 1:
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=2, fontsize=8)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(OUT / "sweeps.png", dpi=200)


def grid_llm():
    d = json.loads(Path("results/llm_rl/llm_rl_10seeds.json").read_text())
    names = ["best rule (triage:edge)", "myopic oracle (oracle:edge)", "LLM policy alone"]
    labels = ["best rule (triage:edge)", "oracle:edge", "LLM policy alone"] + [v["label"].replace("TD3 anchored to the", "TD3 →")
                                                                    .replace("+ shaping", "+ shaping")
                                                                    for v in d["variants"]]
    vals = [np.mean(d["references"][n]) for n in names] + [v["mean"] for v in d["variants"]]
    errs = [None] * 3 + [ci(v["per_seed"]) for v in d["variants"]]
    order = np.argsort(vals)
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    for row, i in enumerate(order):
        is_ref = i < 3
        ax.barh(row, vals[i], height=0.6, color=MUTED if is_ref else C[0], edgecolor=SURFACE, linewidth=2)
        if errs[i] is not None:
            ax.errorbar(vals[i], row, xerr=[[vals[i] - errs[i][0]], [errs[i][1] - vals[i]]], fmt="none", ecolor=INK2,
                        elinewidth=1, capsize=3)
        right = errs[i][1] if errs[i] is not None else vals[i]
        ax.text(right + 2, row, f"{vals[i]:.0f}", va="center", color=INK, fontsize=8)
    ax.set_yticks(range(len(order)), [labels[i] for i in order])
    ax.set_xlim(1150, 1300)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("discounted return, 20 test episodes (axis starts at 1150)")
    ax.set_title("2D grid: TD3 variants (blue, 10 seeds) vs fixed policies (gray)", loc="left")
    fig.tight_layout()
    fig.savefig(OUT / "grid_llm.png", dpi=200)


def behaviour():
    b = json.loads(Path("results/proposal/behaviour.json").read_text())
    bins = list(b["hybrid_td3_g0.98"]["migrated_tte_hist"])[:4]  # nothing migrates more than 2 slots early
    nice = ["> 1 slot after", "0-1 slot after", "0-1 slot before", "1-2 slots before"]
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    x = np.arange(len(bins))
    for j, (name, label) in enumerate((("hybrid_td3_g0.98", "hybrid TD3"), ("triage:late", "rule: late"),
                                       ("triage:edge", "rule: edge"))):
        v = [b[name]["migrated_tte_hist"][k] * 100 for k in bins]
        ax.bar(x + (j - 1) * 0.26, v, width=0.26, color=C[j], edgecolor=SURFACE, linewidth=2, label=label)
    ax.set_xticks(x, nice)
    ax.set_ylabel("% of migrations")
    ax.set_xlabel("when the instance migrates, relative to its vehicle crossing into the next zone")
    ax.set_title("Migration timing, corridor main setting (20 test episodes)", loc="left")
    ax.grid(axis="x", visible=False)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "behaviour.png", dpi=200)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for f in (gamma_reversal, learning_curves, sweeps, grid_llm, behaviour):
        f()
        print("wrote", f.__name__)


if __name__ == "__main__":
    main()
