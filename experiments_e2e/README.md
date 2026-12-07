# experiments_e2e

End-to-end experiments orchestrated with [babydag](https://github.com/itwasabhi/babydag). The stages
just call the repo's existing scripts, and all hyperparameters come from their yaml configs.

    uv run python -m experiments_e2e.baseline status 0 --num_seeds 3
    uv run python -m experiments_e2e.baseline run 0 --num_seeds 3 --task overcooked-v1/cramped_room
    uv run python -m experiments_e2e.baseline run 0 --methods fcp,cole --num_seeds 3
    uv run python -m experiments_e2e.baseline run 0 --only 'seed_1:ego' --rerun  # rerun one stage
    uv run python -m experiments_e2e.baseline generate 0 --num_seeds 3 --template slurm  # cluster jobs

`--methods` (default `fcp,comedi,cole,trajedi`) picks any of the recipes in `recipes/__init__.py`.
`--num_seeds N` builds N independent replicates of each method (own training run(s) and eval each). Their
training seeds are derived from the pipeline seed (the positional `0`) and the replicate index, so a different
pipeline seed gives a fresh set of N replicates.

Outputs: `$BABYDAG_ROOT/Baseline/Baseline_<pipeline seed>/<method>/seed_<i>/<stage>` (default `~/data/jaxaht`). The babydag root only holds experiment outputs. Downloaded
data lives in `$JAXAHT_DATA_DIR` (default: the repo root): the `eval_data` stage fetches the task's heldout/validation
teammates there, skipping files already present, and the loaders resolve `eval_teammates/...`/`val_teammates/...`
config paths against it. Set it wherever jobs run. If compute nodes are offline, pass `--download_data false` and run
`python download_eval_data.py --task <task>` on a login node first.

## Stages per replicate

- Population methods (fcp, brdiv, lbrdiv, comedi): `partners` (`teammate_generation/run.py`, no ego) -> `ego`
  (`ego_agent_training/run.py`, shared `ppo_ego` config, against the saved population) -> `eval`.
- Open-ended methods (cole, trajedi, rotate, paired, open_ended_minimax): `train` (`open_ended_training/run.py`, which
  trains the ego itself) -> `eval`.
- `eval` (`evaluation/run.py --config-name heldout_ego ego_agent.spec=<run>/ego`) plays every ego of the run against
  the task's heldout teammates and saves `heldout_eval_metrics` + `heldout_eval_info.json`. It also waits on `eval_data`.

## The ego output

Every training script (`ego_agent_training/run.py`, `teammate_generation/run.py` with `train_ego=true`,
`open_ended_training/run.py`) writes its ego to `<run dir>/ego/` (`common.save_load_utils.save_ego`):
`ego/params` (orbax, `final_params` with one leading axis of egos) and `ego/agent.yaml` (actor type + the
architecture config). `load_ego_spec(<run dir>/ego)` returns an agent config for `initialize_rl_agent_from_config`,
and `evaluation/run.py ... ego_agent.spec=<run dir>/ego` evaluates it. COLE's ego is its selected population member;
ROTATE/minimax save the ego from the last open-ended iteration.

## Add a method

Write a recipe `(plan, task, *, label, logger_mode, python, deps) -> Handle` whose handle value is a training run
dir containing `ego/`, and register it in `recipes/__init__.py`. For a new population method, add its partner
loader to `PARTNER_LOADERS` in `recipes/population.py`; a new open-ended method only needs `open_ended_recipe(alg)`.
Recipes take any (scoped) Plan, so they can be reused in other experiments.
