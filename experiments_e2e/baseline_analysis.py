"""Compare methods on the heldout set: tables + plots in a results/ dir.

    uv run python -m experiments_e2e.baseline_analysis ~/data/jaxaht/Baseline/baseline_cramped_room_0
    uv run python -m experiments_e2e.baseline_analysis <exp_dir> --methods fcp,cole --out <dir>

Reads `<exp_dir>/<method>/seed_*/eval/heldout_eval_metrics` (+ `heldout_eval_info.json`), as written by
`experiments_e2e.recipes.add_heldout_eval_stage`. Works on partial results: missing replicates are skipped and
reported. Every ego is one run (as in the repo's heldout tables); heldout partners are the tasks.
Scores are the eval's metrics, normalized by the partners' performance bounds when the eval normalized
them (the default), so 1.0 ~ the best-response return for that partner.

Outputs (in --out, default <exp_dir>/results):
    README.md                          overview: summary table + all plots
    summary.csv / summary.md           method x metric: mean and IQM with 95% bootstrap CIs, counts
    per_partner.csv                    method x metric x heldout partner: mean with 95% CI
    aggregate_<metric>.png             mean and IQM with CIs per method
    per_partner_heatmap_<metric>.png   methods x heldout partners
    performance_profile_<metric>.png   fraction of (ego, partner) scores above each threshold
    per_seed_<metric>.png              each replicate's mean score (seed variance)
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

log = logging.getLogger(__name__)

EVAL_STAGE = "eval"
METRICS_NAME = "heldout_eval_metrics"
INFO_NAME = "heldout_eval_info.json"
METRIC_LABELS = {
    "base_return": "base return",
    "returned_episode_returns": "episode return",
    "percent_eaten": "percent eaten",
}
# Categorical slots in fixed order (dataviz reference palette, light mode); a method keeps its color
# in every plot. Past 8 methods, colors repeat but every plot also names methods on an axis/legend.
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK_MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
BOOTSTRAP_REPS = 5000
ZSC_DIRNAME = "zsc"  # cross-play results, if the experiment has them: <out>/zsc (see zsc_analysis.py)


@dataclass
class MethodResults:
    name: str
    replicates: list[str] = field(default_factory=list)  # replicate dirs with results
    missing: list[str] = field(default_factory=list)  # replicate dirs without results
    scores: dict[str, np.ndarray] = field(default_factory=dict)  # metric -> (num_egos, num_partners)
    replicate_of_ego: np.ndarray | None = None  # (num_egos,) index into `replicates`
    partners: list[str] = field(default_factory=list)
    info: dict = field(default_factory=dict)


# ---------------------------------------------------------------- loading

def load_metrics(path: Path) -> dict[str, np.ndarray]:
    from common.save_load_utils import load_train_run

    return {k: np.asarray(v) for k, v in load_train_run(str(path)).items()}


def load_method(exp_dir: Path, method: str, loader=load_metrics) -> MethodResults:
    res = MethodResults(method)
    per_rep: list[dict[str, np.ndarray]] = []
    for rep in sorted((exp_dir / method).glob("seed_*"), key=lambda p: int(p.name.split("_")[-1])):
        eval_dir = rep / EVAL_STAGE
        if not (eval_dir / METRICS_NAME).exists():
            res.missing.append(rep.name)
            continue
        metrics = loader(eval_dir / METRICS_NAME)
        info_path = eval_dir / INFO_NAME
        info = json.loads(info_path.read_text()) if info_path.exists() else {}
        num_partners = next(iter(metrics.values())).shape[1]
        partners = info.get("heldout_names") or [f"partner_{i}" for i in range(num_partners)]
        if res.partners and partners != res.partners:
            raise ValueError(f"{method}/{rep.name} was evaluated on different heldout partners "
                             f"than the other replicates: {partners} vs {res.partners}")
        res.partners, res.info = partners, info or res.info
        res.replicates.append(rep.name)
        # (num_egos, num_partners, num_episodes, num_agents) -> (num_egos, num_partners)
        per_rep.append({k: v.reshape(v.shape[0], v.shape[1], -1).mean(-1) for k, v in metrics.items()
                        if v.ndim >= 3})
    if per_rep:
        keys = set.intersection(*(set(r) for r in per_rep))
        res.scores = {k: np.concatenate([r[k] for r in per_rep]) for k in sorted(keys)}
        res.replicate_of_ego = np.concatenate(
            [np.full(next(iter(r.values())).shape[0], i) for i, r in enumerate(per_rep)])
    return res


def collect_metric_names(results: list[MethodResults]) -> list[str]:
    """The task's headline metrics (common.plot_utils.get_metric_names) present in every method."""
    from common.plot_utils import get_metric_names

    task = next((r.info.get("task") for r in results if r.info.get("task")), "")
    common_keys = set.intersection(*(set(r.scores) for r in results))
    names = [m for m in get_metric_names(task.split("/")[0]) if m in common_keys]
    return names or sorted(common_keys)


# ---------------------------------------------------------------- stats

def compute_bootstrap_ci(data: np.ndarray, stat: str, reps: int = BOOTSTRAP_REPS, seed: int = 0):
    """Point estimate + 95% stratified bootstrap CI (rliable) of `stat` ('mean'|'iqm') over a
    (num_runs, num_tasks) score matrix; runs are resampled within each task."""
    from rliable import library as rly
    from rliable import metrics as rlm

    fn = rlm.aggregate_iqm if stat == "iqm" else rlm.aggregate_mean
    if data.shape[0] < 2:  # nothing to resample
        v = float(fn(data))
        return v, v, v
    np.random.seed(seed)
    point, interval = rly.get_interval_estimates(
        {"x": data}, lambda x: np.array([fn(x)]), reps=reps, confidence_interval_size=0.95)
    return float(point["x"].squeeze()), *map(float, interval["x"].squeeze())


def summarize(results: list[MethodResults], metrics: list[str]):
    summary, per_partner = [], []
    for r in results:
        for m in metrics:
            data = r.scores[m]
            mean, mlo, mhi = compute_bootstrap_ci(data, "mean")
            iqm, ilo, ihi = compute_bootstrap_ci(data, "iqm")
            summary.append(dict(
                method=r.name, metric=m, mean=mean, mean_ci_low=mlo, mean_ci_high=mhi,
                iqm=iqm, iqm_ci_low=ilo, iqm_ci_high=ihi, num_replicates=len(r.replicates),
                num_egos=data.shape[0], num_partners=data.shape[1],
                missing_replicates=" ".join(r.missing)))
            for j, partner in enumerate(r.partners):
                pm, plo, phi = compute_bootstrap_ci(data[:, [j]], "mean")
                per_partner.append(dict(method=r.name, metric=m, partner=partner,
                                        mean=pm, ci_low=plo, ci_high=phi))
    return summary, per_partner


# ---------------------------------------------------------------- plots

def _style(ax, grid_axis="x"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_MUTED)
    ax.tick_params(colors=INK_MUTED, labelcolor=INK)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _score_label(metric: str, normalized: bool) -> str:
    label = METRIC_LABELS.get(metric, metric)
    return f"normalized {label}" if normalized else label


def plot_aggregate(summary, methods, colors, metric, normalized, path):
    rows = {s["method"]: s for s in summary if s["metric"] == metric}
    fig, axes = plt.subplots(1, 2, figsize=(9, 0.55 * len(methods) + 1.6), sharey=True)
    y = np.arange(len(methods))[::-1]
    for ax, stat in zip(axes, ("mean", "iqm")):
        for yi, m in zip(y, methods):
            s = rows[m]
            ax.plot([s[f"{stat}_ci_low"], s[f"{stat}_ci_high"]], [yi, yi], color=colors[m],
                    linewidth=2, solid_capstyle="round")
            ax.plot(s[stat], yi, "o", markersize=9, color=colors[m], markeredgecolor="white",
                    markeredgewidth=2)
            ax.annotate(f"{s[stat]:.2f}", (s[f"{stat}_ci_high"], yi), xytext=(6, 0),
                        textcoords="offset points", va="center", fontsize=9, color=INK_MUTED)
        ax.set_title("Mean" if stat == "mean" else "IQM", loc="left", fontsize=11, color=INK)
        ax.set_xlabel(_score_label(metric, normalized), color=INK_MUTED)
        _style(ax)
    axes[0].set_yticks(y, methods)
    axes[0].set_ylim(-0.6, len(methods) - 0.4)
    fig.suptitle(f"Heldout performance ({METRIC_LABELS.get(metric, metric)}), 95% bootstrap CI",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_heatmap(per_partner, methods, partners, metric, normalized, path):
    vals = {(p["method"], p["partner"]): p["mean"] for p in per_partner if p["metric"] == metric}
    grid = np.array([[vals.get((m, p), np.nan) for p in partners] for m in methods])
    vmax = max(1.0, np.nanmax(grid)) if normalized else np.nanmax(grid)
    vmin = min(0.0, np.nanmin(grid))
    fig, ax = plt.subplots(figsize=(max(6, 0.75 * len(partners) + 2.5), 0.5 * len(methods) + 2.4))
    im = ax.imshow(grid, cmap="Blues", vmin=vmin, vmax=vmax, aspect="auto")
    for i in range(len(methods)):
        for j in range(len(partners)):
            v = grid[i, j]
            if np.isnan(v):
                continue
            dark = (v - vmin) / (vmax - vmin + 1e-12) > 0.6
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if dark else INK)
    ax.set_xticks(range(len(partners)), partners, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(methods)), methods)
    ax.tick_params(length=0, labelcolor=INK)
    for s in ax.spines.values():
        s.set_visible(False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label(_score_label(metric, normalized), color=INK_MUTED)
    cbar.outline.set_visible(False)
    ax.set_title(f"Mean {METRIC_LABELS.get(metric, metric)} per heldout partner", loc="left",
                 fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_profiles(results, colors, metric, normalized, path):
    from rliable import library as rly

    scores = {r.name: r.scores[metric] for r in results}
    hi = max(float(np.max(v)) for v in scores.values())
    lo = min(0.0, min(float(np.min(v)) for v in scores.values()))
    taus = np.linspace(lo, max(1.0, hi) if normalized else hi, 101)
    np.random.seed(0)
    if all(v.shape[0] >= 2 for v in scores.values()):
        profiles, cis = rly.create_performance_profile(scores, taus, reps=2000)
    else:
        profiles = {k: np.array([(v > t).mean() for t in taus]) for k, v in scores.items()}
        cis = {}
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for r in results:
        ax.plot(taus, profiles[r.name], color=colors[r.name], linewidth=2, label=r.name)
        if r.name in cis:
            ax.fill_between(taus, cis[r.name][0], cis[r.name][1], color=colors[r.name], alpha=0.15,
                            linewidth=0)
    ax.set_xlabel(f"{_score_label(metric, normalized)} threshold τ", color=INK_MUTED)
    ax.set_ylabel("fraction of (ego, partner) pairs > τ", color=INK_MUTED)
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False, loc="upper right")
    ax.set_title(f"Performance profile ({METRIC_LABELS.get(metric, metric)})", loc="left",
                 fontsize=12, color=INK)
    _style(ax, grid_axis="both")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_per_seed(results, colors, metric, normalized, path):
    fig, ax = plt.subplots(figsize=(max(5, 1.3 * len(results) + 2), 4.2))
    rng = np.random.default_rng(0)
    for x, r in enumerate(results):
        reps = [r.scores[metric][r.replicate_of_ego == i].mean() for i in range(len(r.replicates))]
        jitter = rng.uniform(-0.12, 0.12, len(reps)) if len(reps) > 1 else np.zeros(1)
        ax.scatter(x + jitter, reps, s=64, color=colors[r.name], edgecolor="white", linewidth=2,
                   zorder=3)
        ax.hlines(np.mean(reps), x - 0.28, x + 0.28, color=INK, linewidth=2, zorder=4)
        for xi, v, name in zip(x + jitter, reps, r.replicates):
            if len(reps) <= 5:
                ax.annotate(name.replace("seed_", "s"), (xi, v), xytext=(7, 0),
                            textcoords="offset points", va="center", fontsize=8, color=INK_MUTED)
    ax.set_xticks(range(len(results)), [r.name for r in results])
    ax.set_xlim(-0.6, len(results) - 0.4)
    ax.set_ylabel(f"mean {_score_label(metric, normalized)}", color=INK_MUTED)
    ax.set_title(f"Per-replicate mean {METRIC_LABELS.get(metric, metric)} (bar = mean of replicates)",
                 loc="left", fontsize=12, color=INK)
    _style(ax, grid_axis="y")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- writing

def _write_csv(rows, path):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _summary_markdown(summary, metrics):
    lines = []
    for m in metrics:
        lines += [f"**{METRIC_LABELS.get(m, m)}** (`{m}`)", "",
                  "| method | mean [95% CI] | IQM [95% CI] | replicates | egos | partners |",
                  "|---|---|---|---|---|---|"]
        rows = sorted((s for s in summary if s["metric"] == m), key=lambda s: -s["mean"])
        for s in rows:
            missing = f" (missing: {s['missing_replicates']})" if s["missing_replicates"] else ""
            lines.append(
                f"| {s['method']} | {s['mean']:.3f} [{s['mean_ci_low']:.3f}, {s['mean_ci_high']:.3f}] "
                f"| {s['iqm']:.3f} [{s['iqm_ci_low']:.3f}, {s['iqm_ci_high']:.3f}] "
                f"| {s['num_replicates']}{missing} | {s['num_egos']} | {s['num_partners']} |")
        lines.append("")
    return "\n".join(lines)


def analyze(exp_dir, out_dir=None, methods=None, loader=load_metrics) -> Path:
    exp_dir = Path(exp_dir).expanduser().resolve()
    out = Path(out_dir).expanduser().resolve() if out_dir else exp_dir / "results"
    if methods is None:
        methods = sorted(p.name for p in exp_dir.iterdir()
                         if p.is_dir() and any(p.glob(f"seed_*/{EVAL_STAGE}")))
    loaded = [load_method(exp_dir, m, loader) for m in methods]
    colors = {m: COLORS[i % len(COLORS)] for i, m in enumerate(methods)}  # fixed by method order
    results = [r for r in loaded if r.scores]
    for r in loaded:
        if r.missing:
            log.warning(f"{r.name}: no heldout results for {', '.join(r.missing)}")
    if not results:
        raise SystemExit(f"No heldout eval results found under {exp_dir} for methods {methods}.")
    partner_sets = {tuple(r.partners) for r in results}
    if len(partner_sets) > 1:
        raise ValueError(f"Methods were evaluated on different heldout sets: {partner_sets}")
    partners = results[0].partners
    normalized = all(r.info.get("normalized", True) for r in results)
    task = results[0].info.get("task", "unknown task")
    names = [r.name for r in results]
    metrics = collect_metric_names(results)

    out.mkdir(parents=True, exist_ok=True)
    summary, per_partner = summarize(results, metrics)
    _write_csv(summary, out / "summary.csv")
    _write_csv(per_partner, out / "per_partner.csv")
    table = _summary_markdown(summary, metrics)
    (out / "summary.md").write_text(table)

    plots = []
    for m in metrics:
        files = [f"aggregate_{m}.png", f"per_partner_heatmap_{m}.png",
                 f"performance_profile_{m}.png", f"per_seed_{m}.png"]
        plot_aggregate(summary, names, colors, m, normalized, out / files[0])
        plot_heatmap(per_partner, names, partners, m, normalized, out / files[1])
        plot_profiles(results, colors, m, normalized, out / files[2])
        plot_per_seed(results, colors, m, normalized, out / files[3])
        plots.append((m, files))

    not_run = [r.name for r in loaded if not r.scores]
    readme = [
        f"# Heldout evaluation: {task}", "",
        f"Experiment: `{exp_dir}`  ",
        f"Methods: {', '.join(names)}"
        + (f" (no results yet: {', '.join(not_run)})" if not_run else ""), "  ",
        f"Heldout partners ({len(partners)}): {', '.join(partners)}", "",
        "Each ego is one run; heldout partners are the tasks. CIs are 95% stratified bootstrap "
        "(rliable). " + ("Scores are normalized per partner by its performance bounds "
                         "(0 = lower bound, 1 = best-response return)." if normalized else
                         "Scores are raw (not normalized)."), "",
        "## Summary", "", table,
    ]
    for m, files in plots:
        readme += [f"## {METRIC_LABELS.get(m, m)}", "",
                   "Aggregate over all heldout partners:", "", f"![]({files[0]})", "",
                   "Per heldout partner:", "", f"![]({files[1]})", "",
                   "Performance profile (higher curve = better on more partners):", "",
                   f"![]({files[2]})", "", "Seed variance:", "", f"![]({files[3]})", ""]
    readme += ["Raw numbers: `summary.csv`, `per_partner.csv`.", ""]
    zsc_table = out / ZSC_DIRNAME / "zsc_summary.md"
    if zsc_table.exists():  # written by experiments_e2e.zsc_analysis (e.g. the syklrbr_zsc experiment)
        from experiments_e2e.zsc_analysis import readme_section

        readme += [readme_section(zsc_table.read_text(), prefix=f"{ZSC_DIRNAME}/", heading="##")]
    (out / "README.md").write_text("\n".join(readme))
    log.info(f"Wrote results to {out}")
    return out


def main(argv=None):
    logging.basicConfig(level=logging.INFO)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("exp_dir", help="experiment dir, e.g. ~/data/jaxaht/Baseline/baseline_cramped_room_0")
    p.add_argument("--methods", default=None,
                   help="comma-separated methods, in plot order (default: all method dirs with an eval)")
    p.add_argument("--out", default=None, help="output dir (default: <exp_dir>/results)")
    args = p.parse_args(argv)
    methods = [m for m in args.methods.split(",") if m] if args.methods else None
    out = analyze(args.exp_dir, args.out, methods)
    print(f"Results: {out}/README.md")


if __name__ == "__main__":
    os.environ.setdefault("JAX_PLATFORMS", "cpu")  # loading metrics doesn't need a GPU
    main()
