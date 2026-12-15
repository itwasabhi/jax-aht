"""Self-play recipes: IPPO trains one parameter-shared agent, which is the method's ego (SP, Other-Play)."""

from collections.abc import Iterable

from babydag import Handle, Plan

from ._config import check_algorithm_config


def make_ippo_recipe(suffix: str = ""):
    """Recipe for IPPO self-play with the config `ippo/<task><suffix>` (e.g. suffix "-otherplay" for
    Other-Play): one `train` stage whose value dir contains `ego/` (see marl/ippo.py)."""

    def add_method_stages(
        plan: Plan, task: str, *, label: str = "baseline", logger_mode: str = "online",
        python: str = "uv run python", deps: Iterable[Handle] = (),
    ) -> Handle:
        config_name = f"{task}{suffix}"
        check_algorithm_config("marl", "ippo", config_name)
        train_dir = plan.dir("train")
        return plan.add_stage(
            "train", deps=list(deps),
            cmds=[f"{python} marl/run.py task={task} label={label} logger.mode={logger_mode} "
                  f"algorithm=ippo/{config_name} hydra.run.dir={train_dir} "
                  f"algorithm.NUM_SEEDS=1 algorithm.TRAIN_SEED={plan.seed('train')}"],
            value=train_dir,
        )

    add_method_stages.__name__ = f"add_ippo{suffix.replace('-', '_')}_stages"
    return add_method_stages
