"""Zero-shot coordination summary of a cross-play matrix over several methods' agents.

    uv run python -m experiments_e2e.zsc_analysis <dir with xp_matrix.npz>

Reads `xp_matrix.npz` as written by `evaluation.population_xp --agents_dir ... --labels <method>/seed_<i> ...`
(labels `<method>/seed_<i>` or `<method>/seed_<i>/<k>` when a run saved several egos) and writes, next to it:

    README.md                          the table and plots below
    zsc_summary.csv / zsc_summary.md   per method, mean with 95% bootstrap CI of
                                       - SP: each agent with itself (the diagonal)
                                       - cross-seed (ZSC): agents of the same method from different training seeds
                                       - cross-method: agents of this method with agents of every other method
    zsc_bars.png                       SP vs cross-seed vs cross-method per method, with CIs
    method_matrix.csv / .png           method x method mean score; the diagonal is the cross-seed score
    agent_matrix.png                   every agent with every agent, labelled, grouped by method

Scores are raw episode returns (e.g. Hanabi 0-25), as in the matrix; pairs are unordered, so run the matrix
with `--both_seats` for games where the seat matters.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from experiments_e2e.baseline_analysis import COLORS, INK, INK_MUTED, _style, compute_bootstrap_ci  # noqa: E402

KINDS = ("sp", "cross_seed", "cross_method")
KIND_LABELS = {"sp": "SP", "cross_seed": "cross-seed (ZSC)", "cross_method": "cross-method"}
KIND_COLORS = dict(zip(KINDS, COLORS))
SUMMARY_MD, README, BARS, METHOD_PNG, AGENT_PNG = (
    "zsc_summary.md", "README.md", "zsc_bars.png", "method_matrix.png", "agent_matrix.png")


def parse_labels(labels):
    """`<method>/seed_<i>[/<k>]` -> (methods, replicates) arrays aligned with the labels."""
    parts = [str(lab).split("/") for lab in labels]
    if any(len(p) < 2 for p in parts):
        raise ValueError(f"Labels must look like <method>/seed_<i>[/<k>], got {list(labels)}")
    return np.array([p[0] for p in parts]), np.array([p[1] for p in parts])


def pair_scores(matrix, methods, replicates):
    """{method: {kind: 1-D scores}} over unordered agent pairs (i < j), plus SP on the diagonal."""
    out = {}
    iu, ju = np.triu_indices(len(methods), k=1)
    for m in dict.fromkeys(methods):
        mine = methods == m
        same = mine[iu] & mine[ju]
        out[m] = {
            "sp": np.diag(matrix)[mine],
            "cross_seed": matrix[iu, ju][same & (replicates[iu] != replicates[ju])],
            "cross_method": matrix[iu, ju][mine[iu] ^ mine[ju]],
        }
    return out


def method_matrix(matrix, methods):
    """(method x method) mean score: off-diagonal over all agent pairs between the two methods, diagonal
    over pairs of the same method from different seeds (NaN when a method has one seed)."""
    names = list(dict.fromkeys(methods))
    out = np.full((len(names), len(names)), np.nan)
    for a, ma in enumerate(names):
        for b, mb in enumerate(names):
            block = matrix[np.ix_(methods == ma, methods == mb)]
            if a == b:
                block = block[~np.eye(len(block), dtype=bool)]
            if block.size:
                out[a, b] = block.mean()
    return names, out


def summarize(scores):
    rows = []
    for m, kinds in scores.items():
        row = {"method": m}
        for kind in KINDS:
            x = kinds[kind]
            if x.size:
                mean, lo, hi = compute_bootstrap_ci(x.reshape(-1, 1), "mean")
            else:
                mean = lo = hi = float("nan")
            row.update({f"{kind}_mean": mean, f"{kind}_ci_low": lo, f"{kind}_ci_high": hi, f"{kind}_n": int(x.size)})
        rows.append(row)
    return rows


def _fmt(row, kind):
    if not row[f"{kind}_n"]:
        return "n/a"
    return f"{row[f'{kind}_mean']:.2f} [{row[f'{kind}_ci_low']:.2f}, {row[f'{kind}_ci_high']:.2f}] (n={row[f'{kind}_n']})"


def plot_method_matrix(names, mat, path):
    fig, ax = plt.subplots(figsize=(1.2 * len(names) + 2.5, 1.0 * len(names) + 1.8))
    im = ax.imshow(mat, cmap="Blues")
    ax.set_xticks(range(len(names)), names, rotation=30, ha="right", color=INK)
    ax.set_yticks(range(len(names)), names, color=INK)
    ax.set_xlabel("partner method", color=INK_MUTED)
    ax.set_ylabel("method", color=INK_MUTED)
    finite = mat[np.isfinite(mat)]
    mid = (finite.min() + finite.max()) / 2 if finite.size else 0
    for (i, j), v in np.ndenumerate(mat):
        if np.isfinite(v):
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=9,
                    color="white" if v > mid else INK)
    ax.set_title("Cross-play by method (diagonal: cross-seed)", color=INK)
    fig.colorbar(im, ax=ax, label="mean return")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_zsc_bars(rows, path):
    """Grouped bars per method: SP, cross-seed (the ZSC score) and cross-method, each with its 95% CI.
    The drop from SP to cross-seed is how much a method relies on seed-specific conventions."""
    names = [r["method"] for r in rows]
    x = np.arange(len(names))
    width = 0.8 / len(KINDS)
    fig, ax = plt.subplots(figsize=(1.5 * len(names) + 2.5, 4.2))
    for k, kind in enumerate(KINDS):
        mean = np.array([r[f"{kind}_mean"] for r in rows], dtype=float)
        err = np.array([[r[f"{kind}_mean"] - r[f"{kind}_ci_low"], r[f"{kind}_ci_high"] - r[f"{kind}_mean"]]
                        for r in rows], dtype=float).T
        xs = x + (k - (len(KINDS) - 1) / 2) * width
        ax.bar(xs, np.nan_to_num(mean), width * 0.92, color=KIND_COLORS[kind], label=KIND_LABELS[kind])
        ax.errorbar(xs, mean, yerr=err, fmt="none", ecolor=INK, elinewidth=1, capsize=3)
        tops = np.array([r[f"{kind}_ci_high"] for r in rows], dtype=float)
        for xi, v, top in zip(xs, mean, tops):  # label above the CI so it doesn't overlap the error bar
            ax.annotate("n/a" if np.isnan(v) else f"{v:.1f}", (xi, 0 if np.isnan(v) else top), xytext=(0, 3),
                        textcoords="offset points", ha="center", va="bottom", fontsize=8, color=INK_MUTED)
    ax.set_xticks(x, names)
    ax.set_ylabel("mean return", color=INK_MUTED)
    ax.set_title("Self-play vs zero-shot coordination, 95% bootstrap CI", loc="left", fontsize=11, color=INK)
    ax.legend(frameon=False, ncols=len(KINDS), loc="upper right", bbox_to_anchor=(1, 1.13))
    _style(ax, grid_axis="y")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_agent_matrix(matrix, labels, methods, path):
    """Every agent with every agent, with tick labels and lines between methods."""
    n = len(labels)
    fig, ax = plt.subplots(figsize=(0.45 * n + 3, 0.42 * n + 2))
    im = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(n), labels, rotation=90, fontsize=8, color=INK)
    ax.set_yticks(range(n), labels, fontsize=8, color=INK)
    ax.set_xlabel("agent 1 (partner)", color=INK_MUTED)
    ax.set_ylabel("agent 0", color=INK_MUTED)
    for b in np.flatnonzero(methods[1:] != methods[:-1]) + 0.5:
        ax.axhline(b, color="white", linewidth=2)
        ax.axvline(b, color="white", linewidth=2)
    if n <= 20:
        mid = (np.nanmin(matrix) + np.nanmax(matrix)) / 2
        for (i, j), v in np.ndenumerate(matrix):
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7,
                    color="white" if v > mid else INK)
    ax.set_title("Cross-play of every agent", loc="left", color=INK)
    fig.colorbar(im, ax=ax, label="mean return", shrink=0.8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def readme_section(table, prefix="", heading="#"):
    """Markdown for the ZSC results; `prefix` is the path from the README to the ZSC dir."""
    return "\n".join([
        f"{heading} Zero-shot coordination (cross-play)", "",
        "Every trained agent plays every other one, both seats averaged. **SP**: an agent with itself. "
        "**Cross-seed (ZSC)**: two agents of the same method from independent training seeds. "
        "**Cross-method**: agents of different methods.", "",
        table, "",
        f"![]({prefix}{BARS})", "",
        "By method (diagonal: cross-seed):", "", f"![]({prefix}{METHOD_PNG})", "",
        "Every agent:", "", f"![]({prefix}{AGENT_PNG})", "",
    ])


def analyze(xp_dir) -> Path:
    xp_dir = Path(xp_dir)
    data = np.load(xp_dir / "xp_matrix.npz")
    matrix, labels = data["matrix"], [str(x) for x in data["labels"]]
    methods, replicates = parse_labels(labels)

    rows = summarize(pair_scores(matrix, methods, replicates))
    with open(xp_dir / "zsc_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    lines = ["| method | " + " | ".join(KIND_LABELS[k] for k in KINDS) + " |",
             "|---|" + "---|" * len(KINDS)]
    lines += ["| " + " | ".join([r["method"], *(_fmt(r, k) for k in KINDS)]) + " |" for r in rows]
    table = ("Mean return with 95% bootstrap CI over unordered agent pairs; n = number of pairs.\n\n"
             + "\n".join(lines) + "\n")
    (xp_dir / SUMMARY_MD).write_text(table)
    plot_zsc_bars(rows, xp_dir / BARS)
    plot_agent_matrix(matrix, labels, methods, xp_dir / AGENT_PNG)
    (xp_dir / README).write_text(readme_section(table) + "Raw numbers: `zsc_summary.csv`, `method_matrix.csv`, "
                                 "`xp_matrix.csv` (`xp_matrix_by_seat.npz`: per seat).\n")

    names, mm = method_matrix(matrix, methods)
    with open(xp_dir / "method_matrix.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([""] + names)
        for n, r in zip(names, mm):
            w.writerow([n] + [f"{v:.4f}" for v in r])
    plot_method_matrix(names, mm, xp_dir / METHOD_PNG)
    return xp_dir


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("xp_dir", help="dir holding xp_matrix.npz from evaluation.population_xp")
    args = p.parse_args(argv)
    out = analyze(args.xp_dir)
    print((out / SUMMARY_MD).read_text())


if __name__ == "__main__":
    main()
