# experiments_e2e

End-to-end experiments orchestrated with [babydag](https://github.com/itwasabhi/babydag). The stages
just call the repo's existing scripts, and all hyperparameters come from their yaml configs.

    uv run python -m experiments_e2e.baseline status 0
    uv run python -m experiments_e2e.baseline run 0 --task lbf/lbf_7x7_nolevels
    uv run python -m experiments_e2e.baseline run 0 --methods fcp,cole --num_seeds 5
    uv run python -m experiments_e2e.baseline run 0 --only 'seed_1:ego' --rerun  # rerun one stage
    uv run python -m experiments_e2e.baseline generate 0 --template slurm  # cluster jobs

`--methods` (default: all of them, `fcp,brdiv,lbrdiv,comedi,cole,trajedi,rotate,paired,open_ended_minimax`) picks
any of the recipes in `recipes/__init__.py`.
`--num_seeds N` (default 3) builds N independent replicates of each method (own training run(s) and eval each). Their
training seeds are derived from the pipeline seed (the positional `0`) and the replicate index, so a different
pipeline seed gives a fresh set of N replicates.

Outputs: `$BABYDAG_ROOT/Baseline/baseline_<layout>_<pipeline seed>/<method>/seed_<i>/<stage>` (default `~/data/jaxaht`;
`<layout>` is the last part of the task, e.g. `baseline_cramped_room_0`), and the comparison in `.../results` there.
Each task gets its own directory, so runs on different tasks never share or skip each other's stages. The babydag root only holds experiment outputs. Downloaded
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

Then one `analysis` stage (after every eval) runs `python -m experiments_e2e.baseline_analysis <exp dir>`.

## The ego output

Every training script (`ego_agent_training/run.py`, `teammate_generation/run.py` with `train_ego=true`,
`open_ended_training/run.py`) writes its ego to `<run dir>/ego/` (`common.save_load_utils.save_ego`):
`ego/params` (orbax, `final_params` with one leading axis of egos) and `ego/agent.yaml` (actor type + the
architecture config). This is the general agents-dir format (`save_agents` / `load_agents_spec`). `load_ego_spec(<run dir>/ego)` returns an agent config for `initialize_rl_agent_from_config`,
and `evaluation/run.py ... ego_agent.spec=<run dir>/ego` evaluates it. COLE's ego is its selected population member;
ROTATE/minimax save the ego from the last open-ended iteration.

## The population output

Every teammate generation method (fcp, brdiv, lbrdiv, comedi) also saves the partners its ego trains against
in the same format, one dir per training seed: `<partners dir>/population/seed_<s>/` (`save_population`). FCP's
is every checkpoint of every partner (`p<partner>_c<checkpoint>`), CoMeDi's is the warmup agent + the confederates,
BRDiv/LBRDiv's are the confederates. Its crossplay matrix is in `<partners dir>/population_xp/seed_<s>/`, and
`python -m evaluation.population_xp --agents_dir <any agents dir> --task <task>` computes one for any agents dir.

Open-ended methods save their teammates the same way, in `<train dir>/population/seed_<s>/` (matrix in
`<train dir>/population_xp/seed_<s>/`, computed after the ego is saved): COLE's is its whole final population
(`cole<i>`, the ego among them); TrajeDi's every checkpoint of every confederate (`conf<p>_c<checkpoint>`); PAIRED's
every checkpoint of its confederate (`conf_c<checkpoint>`); ROTATE's and minimax's the final confederates/partners of
every open-ended iteration (`it<i>_conf<p>` / `it<i>_p<p>`). ROTATE with S5 confederates (`PARTNER_ACTOR_TYPE: s5`)
saves none: the standard format can't rebuild them. Everything else stays in `saved_train_run`.

## Results

`results/README.md` summarizes everything: a table of mean and IQM (95% stratified bootstrap CIs, each ego a run,
heldout partners as tasks) per method and metric, then per metric: an aggregate plot, a methods x heldout-partners
heatmap, a performance profile and a per-replicate plot. Raw numbers are in `summary.csv` and `per_partner.csv`.
Scores are normalized per partner by its performance bounds (1 ~ best-response return) unless the eval disabled it.
The analysis also runs by hand on partial results (missing replicates are reported):

    uv run python -m experiments_e2e.baseline_analysis ~/data/jaxaht/Baseline/baseline_cramped_room_0

## Add a method

Write a recipe `(plan, task, *, label, logger_mode, python, deps) -> Handle` whose handle value is a training run
dir containing `ego/`, and register it in `recipes/__init__.py`. For a new population method, add its partner
loader to `PARTNER_LOADERS` in `recipes/population.py`; a new open-ended method only needs `make_open_ended_recipe(alg)`.
Recipes take any (scoped) Plan, so they can be reused in other experiments.

## SyKLRBR zero-shot coordination experiment

`experiments_e2e/syklrbr_zsc.py` (default task: `hanabi`) trains IPPO self-play (`sp`), IPPO Other-Play (`op`) and three
SyKLRBR variants (`syklrbr`: uniform-random k0; `syklrbr_ch`: cognitive hierarchy; `syklrbr_ippo_k0`: FCP-style IPPO k0),
each with `num_seeds` independent replicates, then tests every resulting policy for zero-shot coordination:

    uv run python -m experiments_e2e.syklrbr_zsc status 0
    uv run python -m experiments_e2e.syklrbr_zsc run 0 --methods sp,op,syklrbr --num_seeds 3
    uv run python -m experiments_e2e.syklrbr_zsc generate 0 --template slurm

- SP/OP: one `train` stage (`marl/run.py`); the IPPO agent is the ego. SyKLRBR: `partners` (the level hierarchy,
  config `syklrbr/<task>[-<variant>]`) -> `ego` (the best response to the levels, shared `ppo_ego` trainer).
- `eval` per replicate + `analysis`: the heldout comparison, exactly as in the baseline experiment (`results/`).
- `zsc`: `evaluation.population_xp` plays every ego with every other ego in both seats (`--both_seats`), then
  `experiments_e2e.zsc_analysis` writes `results/zsc/zsc_summary.md` (per method: self-play, cross-seed = the
  ZSC score, cross-method; mean with bootstrap CI) and `method_matrix.png`. Cross-seed needs `num_seeds >= 2`.

Outputs: `$BABYDAG_ROOT/SyKLRBR/zsc_<layout>_<pipeline seed>/...`.
