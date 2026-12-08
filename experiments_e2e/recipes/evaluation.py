"""Evaluation stages that work on any recipe's output."""

from collections.abc import Iterable

from babydag import Handle, Plan


def add_heldout_eval_stage(
    plan: Plan,
    ego: Handle,
    task: str,
    *,
    label: str = "baseline",
    name: str = "eval",
    python: str = "uv run python",
    deps: Iterable[Handle] = (),
) -> Handle:
    """Adds a stage that plays the ego(s) a recipe produced against the heldout set.

    `ego.value` must be a training run dir holding the standard `ego/` output that every training script
    writes (common.save_load_utils.save_ego), so this works for any method. `deps` should include the
    stage that downloads the heldout teammates. Results land in the returned handle's value dir
    (`heldout_eval_metrics` + `heldout_eval_info.json`).
    """
    out_dir = plan.dir(name)
    return plan.add_stage(
        name, deps=[ego, *deps],
        cmds=[f"{python} evaluation/run.py --config-name heldout_ego task={task} label={label} "
              f"hydra.run.dir={out_dir} ego_agent.spec={ego.value}/ego ego_agent.test_mode=false"],
        value=out_dir,
    )
