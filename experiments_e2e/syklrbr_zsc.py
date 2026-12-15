"""SyKLRBR zero-shot coordination experiment: self-play, Other-Play and SyKLRBR variants on Hanabi.

    uv run python -m experiments_e2e.syklrbr_zsc status 0
    uv run python -m experiments_e2e.syklrbr_zsc run 0 --methods sp,syklrbr --num_seeds 2
    uv run python -m experiments_e2e.syklrbr_zsc generate 0 --template slurm

Methods (recipes in `experiments_e2e/recipes`; hyperparameters in the per-task yamls):
    sp               IPPO self-play                             marl/configs/algorithm/ippo/<task>.yaml
    op               IPPO Other-Play                            marl/configs/algorithm/ippo/<task>-otherplay.yaml
    syklrbr          SyKLRBR, uniform-random k0, klr            teammate_generation/.../syklrbr/<task>.yaml
    syklrbr_ch       SyKLRBR, random k0, cognitive hierarchy    .../syklrbr/<task>-ch.yaml
    syklrbr_ippo_k0  SyKLRBR, FCP-style IPPO k0, klr            .../syklrbr/<task>-ippo-k0.yaml
SP/OP train one agent which is the evaluated policy. SyKLRBR methods train the hierarchy (`partners`) and
then the best response to it with the shared ppo_ego trainer (`ego`), which is the evaluated policy.

Each of `num_seeds` replicates per method is an independent chain ending in its ego. Two evaluations:
    eval (per replicate)  heldout partners (rule-based bots, OBL, BC human proxies, IPPO), as in Baseline;
                          compared by the `analysis` stage in results/.
    zsc                   cross-play of every ego with every other ego (both seats averaged), then a summary
                          of self-play, cross-seed (ZSC) and cross-method scores in results/zsc/.
results/README.md (written last, by `analysis`) shows both: heldout tables/plots, then the ZSC table and plots.

Artifacts: $BABYDAG_ROOT/SyKLRBR/zsc_<layout>_<pipeline seed>/<method>/seed_<i>/<stage> (default root
~/data/jaxaht). Data handling (eval_data, JAXAHT_DATA_DIR, --download_data) is as in experiments_e2e.baseline.
"""

import os

import babydag

from experiments_e2e.recipes import RECIPES, add_heldout_eval_stage


class SyKLRBRZSC:
    methods = ["sp", "op", "syklrbr", "syklrbr_ch", "syklrbr_ippo_k0"]
    task = "mini-hanabi"
    num_seeds = 3  # independent replicates of each method; cross-seed play needs at least 2
    zsc_episodes = 256  # episodes per ordered pair of egos in the cross-play matrix
    label = "syklrbr_zsc"
    logger_mode = "online"
    download_data = True  # add the eval_data stage; false to use data already in $JAXAHT_DATA_DIR

    def python(self):
        return "uv run python"

    def experiment_dir(self, seed):
        return f"SyKLRBR/zsc_{self.task.split('/')[-1]}_{seed}"

    def build(self, plan):
        unknown = [m for m in self.methods if m not in RECIPES]
        if unknown:
            raise ValueError(f"Unknown methods {unknown}. Available: {sorted(RECIPES)}")
        deps = []
        if self.download_data:
            deps.append(plan.add_stage(
                "eval_data", cmds=[f"{self.python()} download_eval_data.py --task {self.task}"],
            ))
        egos, evals = [], []
        for method in self.methods:
            for i in range(self.num_seeds):
                rep = plan.scope(method).scope(f"seed_{i}")
                ego = RECIPES[method](
                    rep, self.task,
                    label=self.label, logger_mode=self.logger_mode, python=self.python(),
                )
                egos.append((f"{method}/seed_{i}", ego))
                evals.append(add_heldout_eval_stage(
                    rep, ego, self.task, label=self.label, python=self.python(), deps=deps,
                ))
        zsc_dir = plan.dir("results", "zsc")
        zsc = plan.add_stage(
            "zsc", deps=[ego for _, ego in egos],
            cmds=[f"{self.python()} -m evaluation.population_xp --task {self.task} --both_seats "
                  f"--episodes {self.zsc_episodes} --seed {plan.seed('zsc')} --out {zsc_dir} "
                  f"--agents_dir {' '.join(f'{ego.value}/ego' for _, ego in egos)} "
                  f"--labels {' '.join(label for label, _ in egos)}",
                  f"{self.python()} -m experiments_e2e.zsc_analysis {zsc_dir}"],
            value=zsc_dir,
        )
        plan.add_stage(
            "analysis", deps=[*evals, zsc],  # its README also shows the ZSC results
            cmds=[f"{self.python()} -m experiments_e2e.baseline_analysis {plan.dir()} "
                  f"--methods {','.join(self.methods)} --out {plan.dir('results')}"],
        )


if __name__ == "__main__":
    babydag.main(SyKLRBRZSC, root_dir=os.environ.get("BABYDAG_ROOT", "~/data/jaxaht"))
