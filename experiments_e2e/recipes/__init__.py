"""Method recipes: functions that add one replicate of a method to a babydag Plan.

A recipe is `(plan, task, *, label, logger_mode, python, deps) -> Handle`; the handle's value is a
training run dir containing the standard `ego/` output, so `heldout_eval` can evaluate any method.
"""

from .evaluation import heldout_eval
from .open_ended import open_ended_recipe
from .population import PARTNER_LOADERS, population_recipe, ppo_ego_stage

RECIPES = {
    **{alg: population_recipe(alg) for alg in PARTNER_LOADERS},
    **{alg: open_ended_recipe(alg) for alg in ("cole", "trajedi", "rotate", "paired", "open_ended_minimax")},
}

__all__ = ["RECIPES", "heldout_eval", "open_ended_recipe", "population_recipe", "ppo_ego_stage"]
