"""Method recipes: functions that add one replicate of a method to a babydag Plan.

A recipe is `(plan, task, *, label, logger_mode, python, deps) -> Handle`; the handle's value is a
training run dir containing the standard `ego/` output, so `add_heldout_eval_stage` can evaluate any method.
"""

from .evaluation import add_heldout_eval_stage
from .open_ended import make_open_ended_recipe
from .population import PARTNER_LOADERS, add_ppo_ego_stage, make_population_recipe
from .selfplay import make_ippo_recipe

RECIPES = {
    **{alg: make_population_recipe(alg) for alg in PARTNER_LOADERS},
    # SyKLRBR variants: config syklrbr/<task>-<variant>
    "syklrbr_ch": make_population_recipe("syklrbr", variant="ch"),
    "syklrbr_ippo_k0": make_population_recipe("syklrbr", variant="ippo-k0"),
    **{alg: make_open_ended_recipe(alg) for alg in ("cole", "trajedi", "rotate", "paired", "open_ended_minimax")},
    # IPPO self-play: config ippo/<task> (sp) or ippo/<task>-otherplay (op)
    "sp": make_ippo_recipe(""),
    "op": make_ippo_recipe("-otherplay"),
}

__all__ = [
    "RECIPES", "add_heldout_eval_stage", "add_ppo_ego_stage", "make_ippo_recipe", "make_open_ended_recipe",
    "make_population_recipe",
]
