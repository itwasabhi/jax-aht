"""Population recipes: teammate population -> PPO ego trained against it (FCP, BRDiv, LBRDiv, CoMeDi)."""

from collections.abc import Callable, Iterable

from babydag import Handle, Plan

from ._config import check_algorithm_config, load_algorithm_config

PPO_PARTNER = "algorithm.partner_agent.ippo"


def _fcp_partner_overrides(task: str) -> list[str]:
    # FCP saves (seeds, pop, ckpts, ...) checkpoints of mlp agents; the fcp loader flattens them.
    return ["ckpt_key=checkpoints", "idx_list=null", "+custom_loader.name=fcp"]


def _make_conf_partner_overrides(alg: str) -> Callable[[str], list[str]]:
    # BRDiv/LBRDiv/CoMeDi confederates: conditional-critic actors sized by the population size.
    def overrides(task: str) -> list[str]:
        cfg = load_algorithm_config("teammate_generation", alg, task)
        return ["actor_type=actor_with_conditional_critic", "ckpt_key=final_params_conf",
                "idx_list=null", f"+POP_SIZE={cfg['PARTNER_POP_SIZE']}",
                f"+ACTIVATION={cfg.get('ACTIVATION', 'tanh')}"]
    return overrides


PARTNER_LOADERS = {
    "fcp": _fcp_partner_overrides,
    "brdiv": _make_conf_partner_overrides("brdiv"),
    "lbrdiv": _make_conf_partner_overrides("lbrdiv"),
    "comedi": _make_conf_partner_overrides("comedi"),
}


def add_ppo_ego_stage(
    plan: Plan, task: str, partners: Handle, partner_overrides: list[str], *,
    common: str, python: str, deps: Iterable[Handle] = (),
) -> Handle:
    """Adds the `ego` stage: `ego_agent_training/run.py` (ppo_ego yaml) against the population saved in
    `partners.value`. Every population method shares this trainer, so egos get the same budget. Value =
    the run dir, which holds the standard `ego/` output."""
    ego_dir = plan.dir("ego")
    overrides = " ".join(f"{PPO_PARTNER}.{o}" if not o.startswith("+") else f"+{PPO_PARTNER}.{o[1:]}"
                         for o in [f"path={partners.value}/saved_train_run", *partner_overrides])
    return plan.add_stage(
        "ego", deps=[partners, *deps],
        cmds=[f"{python} ego_agent_training/run.py {common} hydra.run.dir={ego_dir} run_heldout_eval=false "
              f"algorithm.TRAIN_SEED={plan.seed('ego')} {overrides}"],
        value=ego_dir,
    )


def make_population_recipe(alg: str):
    """Recipe for a teammate-generation method `alg`: partners -> ego. Returns the ego stage's handle."""
    partner_overrides = PARTNER_LOADERS[alg]

    def add_method_stages(
        plan: Plan, task: str, *, label: str = "baseline", logger_mode: str = "online",
        python: str = "uv run python", deps: Iterable[Handle] = (),
    ) -> Handle:
        """Stages (prefixed by the plan's scope): partners -> ego. Both are existing repo scripts; every
        hyperparameter comes from their per-task yaml configs. `deps` are extra upstream stages the ego
        stage waits on. The ego stage's value dir contains `ego/` (see common.save_load_utils.save_ego)."""
        check_algorithm_config("teammate_generation", alg, task)
        common = f"task={task} label={label} logger.mode={logger_mode}"
        partners_dir = plan.dir("partners")
        partners = plan.add_stage(
            "partners",
            cmds=[f"{python} teammate_generation/run.py {common} algorithm={alg}/{task} "
                  f"train_ego=false run_heldout_eval=false hydra.run.dir={partners_dir} "
                  f"algorithm.NUM_SEEDS=1 algorithm.TRAIN_SEED={plan.seed('partners')}"],
            value=partners_dir,
        )
        return add_ppo_ego_stage(plan, task, partners, partner_overrides(task),
                             common=common, python=python, deps=deps)

    add_method_stages.__name__ = f"add_{alg}_stages"
    return add_method_stages
