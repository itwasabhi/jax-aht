"""Baseline experiment: train AHT baselines end to end, evaluate them on the heldout set, compare them.

    uv run python -m experiments_e2e.baseline status 0 --num_seeds 3
    uv run python -m experiments_e2e.baseline run 0 --methods fcp,cole --num_seeds 3
    uv run python -m experiments_e2e.baseline generate 0 --num_seeds 3 --template slurm

For each method in `methods`, each of the `num_seeds` replicates is an independent chain (population
methods: partners -> ego -> eval; open-ended methods: train -> eval) with its own training seeds, derived
from the pipeline seed and the replicate index. Every training script writes its ego in the standard
`ego/` format, so one `eval` stage serves all methods. A final `analysis` stage compares the methods and
writes tables and plots to `results/`. Hyperparameters live in the repo's yaml configs, not here.
Artifacts go to $BABYDAG_ROOT/Baseline/Baseline_<pipeline seed>/<method>/seed_<i>/<stage> and
.../Baseline_<pipeline seed>/results (default root: ~/data/jaxaht).

Downloaded data (heldout/validation teammates) is not experiment output: the `eval_data` stage puts
it in $JAXAHT_DATA_DIR (default: the repo root), where the loaders look, and skips files already
there. Stages inherit JAXAHT_DATA_DIR from the environment, so set it wherever jobs run. Pass
--download_data false if compute nodes have no internet, and fetch the data beforehand on a login
node with `python download_eval_data.py --task <task>`.
"""

import os

import babydag

from experiments_e2e.recipes import RECIPES, heldout_eval


class Baseline:
    methods = ["fcp", "comedi", "cole", "trajedi"]  # any of RECIPES
    task = "overcooked-v1/cramped_room"
    num_seeds = 1  # independent replicates of each method, each trained and evaluated
    label = "baseline"
    logger_mode = "offline"
    download_data = True  # add the eval_data stage; false to use data already in $JAXAHT_DATA_DIR

    def python(self):
        return "uv run python"

    def build(self, plan):
        unknown = [m for m in self.methods if m not in RECIPES]
        if unknown:
            raise ValueError(f"Unknown methods {unknown}. Available: {sorted(RECIPES)}")
        deps = []
        if self.download_data:
            deps.append(plan.add_stage(
                "eval_data", cmds=[f"{self.python()} download_eval_data.py --task {self.task}"],
            ))
        evals = []
        for method in self.methods:
            for i in range(self.num_seeds):
                rep = plan.scope(method).scope(f"seed_{i}")
                ego = RECIPES[method](
                    rep, self.task,
                    label=self.label, logger_mode=self.logger_mode, python=self.python(),
                )
                evals.append(heldout_eval(
                    rep, ego, self.task, label=self.label, python=self.python(), deps=deps,
                ))
        plan.add_stage(
            "analysis", deps=evals,
            cmds=[f"{self.python()} -m experiments_e2e.analysis {plan.dir()} "
                  f"--methods {','.join(self.methods)} --out {plan.dir('results')}"],
        )


if __name__ == "__main__":
    babydag.main(Baseline, root_dir=os.environ.get("BABYDAG_ROOT", "~/data/jaxaht"))
