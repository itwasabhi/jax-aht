"""Open-ended recipes: the method trains its ego itself (COLE, TrajeDi, ROTATE, PAIRED, minimax)."""

from collections.abc import Iterable

from babydag import Handle, Plan

from ._config import check_algorithm_config


def make_open_ended_recipe(alg: str):
    """Recipe for an `open_ended_training/run.py` method `alg`: one `train` stage that outputs the ego."""

    def add_method_stages(
        plan: Plan, task: str, *, label: str = "baseline", logger_mode: str = "online",
        python: str = "uv run python", deps: Iterable[Handle] = (),
    ) -> Handle:
        """Adds the `train` stage (hyperparameters from the per-task yaml, no built-in heldout eval) and
        returns its handle; the value dir contains `ego/` (see common.save_load_utils.save_ego)."""
        check_algorithm_config("open_ended_training", alg, task)
        train_dir = plan.dir("train")
        return plan.add_stage(
            "train", deps=list(deps),
            cmds=[f"{python} open_ended_training/run.py task={task} label={label} logger.mode={logger_mode} "
                  f"algorithm={alg}/{task} run_heldout_eval=false hydra.run.dir={train_dir} "
                  f"algorithm.NUM_SEEDS=1 algorithm.TRAIN_SEED={plan.seed('train')}"],
            value=train_dir,
        )

    add_method_stages.__name__ = f"add_{alg}_stages"
    return add_method_stages
