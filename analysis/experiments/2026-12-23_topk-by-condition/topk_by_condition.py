"""2026-12-23 top-k curves by game condition (15 all-human environments).

Produces a 5 x 3 small-multiples version of main-text Fig. 3 (R2_topk_curves)
broken down by the 15 all-human environments in Table S1 order:
  - 5 rows: the 5 stat profiles
  - 3 columns: the 3 environments per profile (each with a distinct optimal
    role combination)

Uses the exact same data loading, value-ranking, and cluster-bootstrap
conventions as 2026-06-07-instrumental-rationality/instrumental_rationality.py
and asserts exact reproduction of the aggregate Fig. 3 numbers before plotting.

Run from analysis/:
    uv run python experiments/2026-12-23_topk-by-condition/topk_by_condition.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
V2_DIR = SCRIPT_DIR.parent / "2026-06-05-paper-figures-v2"
sys.path.insert(0, str(V2_DIR))

from common import compute_rank_rows, load_human_team_records  # noqa: E402

N_BOOT = 10_000
SEED = 0

# Exact aggregate reproduction targets from Fig. 3 / instrumental_rationality.py
EXPECTED = {
    "n_stages": 721,
    "mean_rank": 9.71,
    "top1": 11.7,
    "top5": 42.4,
    "bottom5": 8.3,
}

# Table S1 order: 5 rows (stat profiles) x 3 columns (environments)
TABLE_S1_GRID = [
    ("114,222,222", [(1, "114_222_222_FFF", "FFF"), (2, "114_222_222_MFT", "MFT"), (3, "114_222_222_MMM", "MMM")]),
    ("141,222,222", [(4, "141_222_222_MFF", "MFF"), (5, "141_222_222_TFF", "TFF"), (6, "141_222_222_TFM", "TFM")]),
    ("222,222,222", [(7, "222_222_222_FFF", "FFF"), (8, "222_222_222_FFT", "FFT"), (9, "222_222_222_FTM", "FTM")]),
    ("411,141,114", [(10, "411_141_114_FFM", "FFM"), (11, "411_141_114_FTF", "FTF"), (12, "411_141_114_FTM", "FTM")]),
    ("411,222,222", [(13, "411_222_222_FFT", "FFT"), (14, "411_222_222_FMM", "FMM"), (15, "411_222_222_FTM", "FTM")]),
]

HUMAN_COLOR = "#000000"
ACCENT_COLOR = "#8e44ad"
REF_COLOR = "#999999"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 7,
    "axes.labelsize": 7,
    "xtick.labelsize": 6,
    "ytick.labelsize": 6,
    "legend.fontsize": 6.5,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.2,
    "ytick.major.size": 2.2,
})


def curves_from_ranks(ranks: np.ndarray):
    """Top-K / Bottom-K cumulative curves (length 27) from 1-indexed ranks."""
    n = len(ranks)
    c = np.cumsum(np.bincount(ranks, minlength=28)[1:28]) / n
    top = c
    bot = np.empty(27)
    bot[:-1] = 1.0 - c[:26][::-1]
    bot[-1] = 1.0
    return top, bot


def boot_curves(cluster: np.ndarray, ranks: np.ndarray,
                n_boot: int = N_BOOT, seed: int = SEED):
    """95% percentile cluster-bootstrap CI bands over team-rounds."""
    rng = np.random.default_rng(seed)
    _, inv = np.unique(cluster, return_inverse=True)
    n_clusters = int(inv.max()) + 1
    members = [np.flatnonzero(inv == c) for c in range(n_clusters)]
    top_b = np.empty((n_boot, 27))
    bot_b = np.empty((n_boot, 27))
    for b in range(n_boot):
        picked = rng.integers(0, n_clusters, n_clusters)
        idx = np.concatenate([members[c] for c in picked])
        top_b[b], bot_b[b] = curves_from_ranks(ranks[idx])
    return (np.percentile(top_b, [2.5, 97.5], axis=0),
            np.percentile(bot_b, [2.5, 97.5], axis=0))


def check_reproduction(rows):
    ranks = np.array([r["rank"] for r in rows])
    top, bot = curves_from_ranks(ranks)
    got = {
        "n_stages": len(ranks),
        "mean_rank": round(float(ranks.mean()), 2),
        "top1": round(float(top[0]) * 100, 1),
        "top5": round(float(top[4]) * 100, 1),
        "bottom5": round(float(bot[4]) * 100, 1),
    }
    print("[topk_by_condition] aggregate reproduction check:")
    for k, v in EXPECTED.items():
        status = "OK" if got[k] == v else "MISMATCH"
        print(f"  {k}: expected {v}, got {got[k]}  [{status}]")
    assert got == EXPECTED, f"Aggregate reproduction failed: {got}"


def main():
    records = load_human_team_records()
    rows = compute_rank_rows(records)
    check_reproduction(rows)

    ks = np.arange(1, 28)
    uniform = ks / 27.0

    # PNAS two-column full-page grid: 7.0 in wide x 8.0 in tall
    fig, axes = plt.subplots(
        5, 3, figsize=(7.0, 8.0), sharex=True, sharey=True
    )

    summary_rows = []

    for r_idx, (profile_lbl, envs) in enumerate(TABLE_S1_GRID):
        for c_idx, (env_num, env_id, opt_lbl) in enumerate(envs):
            ax = axes[r_idx, c_idx]
            sub = [row for row in rows if row["env_id"] == env_id]
            assert len(sub) > 0, f"No rows found for {env_id}"

            ranks = np.array([row["rank"] for row in sub])
            cluster = np.array([row["record_idx"] for row in sub])
            n_rounds = len(np.unique(cluster))
            n_stages = len(ranks)

            top, bot = curves_from_ranks(ranks)
            top_ci, bot_ci = boot_curves(
                cluster, ranks, n_boot=N_BOOT, seed=SEED + 100 + env_num
            )

            # Plot uniform reference, Bottom-K, Top-K (matching Fig. 3)
            ax.plot(ks, uniform, "--", color=REF_COLOR, linewidth=0.75,
                    zorder=1, label="Uniform random (K/27)")

            ax.fill_between(ks, bot_ci[0], bot_ci[1], color=ACCENT_COLOR,
                            alpha=0.18, linewidth=0, zorder=2)
            ax.plot(ks, bot, "s-", color=ACCENT_COLOR, markersize=1.4,
                    linewidth=0.9, zorder=3, label="Bottom-K")

            ax.fill_between(ks, top_ci[0], top_ci[1], color=HUMAN_COLOR,
                            alpha=0.15, linewidth=0, zorder=2)
            ax.plot(ks, top, "o-", color=HUMAN_COLOR, markersize=1.4,
                    linewidth=0.9, zorder=4, label="Top-K")

            # Clean panel title & compact Top-1 / Top-5 stats
            ax.set_title(
                f"#{env_num}: {opt_lbl}  (n = {n_rounds} rounds, {n_stages} stages)",
                fontsize=6.5, fontweight="bold", pad=3.5,
            )
            ax.text(
                0.04, 0.94,
                f"Top-1: {top[0]:.0%}\nTop-5: {top[4]:.0%}",
                transform=ax.transAxes, fontsize=5.8, color="#333333",
                va="top", ha="left",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white",
                          edgecolor="none", alpha=0.75),
                zorder=5,
            )

            ax.set_xlim(0.5, 27.5)
            ax.set_xticks([1, 5, 10, 15, 20, 25, 27])
            ax.set_ylim(0, 1.03)
            ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
            ax.spines[["top", "right"]].set_visible(False)

            if c_idx == 0:
                ax.set_ylabel(
                    f"{profile_lbl}\nFraction of stages",
                    fontsize=6.5, labelpad=4,
                )
            if r_idx == 4:
                ax.set_xlabel("K (number of best / worst combos)", fontsize=6.5)

            summary_rows.append({
                "env_num": env_num,
                "profile": profile_lbl,
                "env_id": env_id,
                "opt": opt_lbl,
                "n_rounds": n_rounds,
                "n_stages": n_stages,
                "mean_rank": float(ranks.mean()),
                "top1": float(top[0]),
                "top1_ci": (float(top_ci[0, 0]), float(top_ci[1, 0])),
                "top5": float(top[4]),
                "top5_ci": (float(top_ci[0, 4]), float(top_ci[1, 4])),
                "bot5": float(bot[4]),
                "bot5_ci": (float(bot_ci[0, 4]), float(bot_ci[1, 4])),
            })

    # Shared legend centered above the grid
    handles, labels = axes[0, 0].get_legend_handles_labels()
    order = [labels.index(lbl) for lbl in
             ("Top-K", "Bottom-K", "Uniform random (K/27)")]
    fig.legend(
        [handles[i] for i in order], [labels[i] for i in order],
        loc="upper center", bbox_to_anchor=(0.52, 0.995),
        ncol=3, frameon=False, handlelength=1.8, columnspacing=1.5,
    )

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.968), h_pad=0.9, w_pad=0.7)

    for ext, kw in (("png", {"dpi": 300}), ("pdf", {})):
        out_path = SCRIPT_DIR / f"SI_topk_by_condition.{ext}"
        fig.savefig(out_path, bbox_inches="tight", facecolor="white", **kw)
        print(f"[topk_by_condition] wrote {out_path}")
    plt.close(fig)

    # Write summary.md
    lines = [
        "# Top-K / Bottom-K Role-Combination Curves by Game Condition",
        "",
        "Matches main-text Fig. 3 (`R2_topk_curves.pdf`) broken down across the 15 all-human environments (Table S1 order).",
        "CIs are 95% cluster bootstraps over team-rounds within each environment (10,000 resamples).",
        "",
        "Chance baselines: Top-1 = 3.7%, Top-5 = 18.5%, Bottom-5 = 18.5%, Mean rank = 14.0.",
        "",
        "| # | Profile | Opt | Rounds | Stages | Mean rank | Top-1 (95% CI) | Top-5 (95% CI) | Bottom-5 (95% CI) |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for s in summary_rows:
        lines.append(
            f"| {s['env_num']} | `{s['profile']}` | {s['opt']} "
            f"| {s['n_rounds']} | {s['n_stages']} | {s['mean_rank']:.2f} "
            f"| {s['top1']:.1%} ({s['top1_ci'][0]:.1%}–{s['top1_ci'][1]:.1%}) "
            f"| {s['top5']:.1%} ({s['top5_ci'][0]:.1%}–{s['top5_ci'][1]:.1%}) "
            f"| {s['bot5']:.1%} ({s['bot5_ci'][0]:.1%}–{s['bot5_ci'][1]:.1%}) |"
        )

    n_top5_above = sum(1 for s in summary_rows if s["top5"] > 5 / 27)
    n_top5_ci_above = sum(1 for s in summary_rows if s["top5_ci"][0] > 5 / 27)
    n_rank_below = sum(1 for s in summary_rows if s["mean_rank"] < 14.0)
    n_bot5_below = sum(1 for s in summary_rows if s["bot5"] < 5 / 27)
    lines += [
        "",
        "## Quick checks",
        f"- Environments with mean rank better than chance (< 14.0): **{n_rank_below} / 15**",
        f"- Environments with Top-5 above chance (> 18.5%): **{n_top5_above} / 15** (95% CI strictly above chance: **{n_top5_ci_above} / 15**)",
        f"- Environments with Bottom-5 below chance (< 18.5%): **{n_bot5_below} / 15**",
    ]
    md_path = SCRIPT_DIR / "summary.md"
    md_path.write_text("\n".join(lines) + "\n")
    print(f"[topk_by_condition] wrote {md_path}")


if __name__ == "__main__":
    main()
