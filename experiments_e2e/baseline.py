"""Baseline experiment: train AHT baselines end to end, evaluate them on the heldout set, compare them.

    uv run python -m experiments_e2e.baseline status 0
    uv run python -m experiments_e2e.baseline run 0 --methods fcp,cole --num_seeds 5
    uv run python -m experiments_e2e.baseline generate 0 --template slurm

For each method in `methods`, each of the `num_seeds` replicates is an independent chain (population
methods: partners -> ego -> eval; open-ended methods: train -> eval) with its own training seeds, derived
from the pipeline seed and the replicate index. Every training script writes its ego in the standard
`ego/` format, so one `eval` stage serves all methods. A final `analysis` stage compares the methods and
writes tables and plots to `results/`. Hyperparameters live in the repo's yaml configs, not here.
Artifacts go to $BABYDAG_ROOT/Baseline/baseline_<layout>_<pipeline seed>/<method>/seed_<i>/<stage> and
.../baseline_<layout>_<pipeline seed>/results (default root: ~/data/jaxaht), where <layout> is the last part
of the task (e.g. baseline_cramped_room_0), so each task gets its own directory.

Downloaded data (heldout/validation teammates) is not experiment output: the `eval_data` stage puts
it in $JAXAHT_DATA_DIR (default: the repo root), where the loaders look, and skips files already
there. Stages inherit JAXAHT_DATA_DIR from the environment, so set it wherever jobs run. Pass
--download_data false if compute nodes have no internet, and fetch the data beforehand on a login
node with `python download_eval_data.py --task <task>`.
"""

import os

import babydag

from experiments_e2e.recipes import RECIPES, add_heldout_eval_stage


class Baseline:
    # every method in RECIPES: population methods (partners -> ego), then open-ended ones (train)
    methods = ["fcp", "brdiv", "lbrdiv", "comedi", "cole", "trajedi", "rotate", "paired", "open_ended_minimax"]
    task = "overcooked-v1/cramped_room"
    num_seeds = 3  # independent replicates of each method, each trained and evaluated
    label = "baseline"
    logger_mode = "online"
    download_data = True  # add the eval_data stage; false to use data already in $JAXAHT_DATA_DIR

    def python(self):
        return "uv run python"

    def experiment_dir(self, seed):
        # Per task, so a run on another task never reuses (or skips as done) this task's stages.
        return f"Baseline/baseline_{self.task.split('/')[-1]}_{seed}"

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
                evals.append(add_heldout_eval_stage(
                    rep, ego, self.task, label=self.label, python=self.python(), deps=deps,
                ))
        plan.add_stage(
            "analysis", deps=evals,
            cmds=[f"{self.python()} -m experiments_e2e.baseline_analysis {plan.dir()} "
                  f"--methods {','.join(self.methods)} --out {plan.dir('results')}"],
        )


if __name__ == "__main__":
    babydag.main(Baseline, root_dir=os.environ.get("BABYDAG_ROOT", "~/data/jaxaht"))
