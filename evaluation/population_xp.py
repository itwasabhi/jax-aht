"""Crossplay matrix of a folder of agents, e.g. the partner population a teammate generation run trains
its ego against.

The folder is in the standard agents-dir format (`common.save_load_utils.save_agents`: `params` with one
leading agent axis + `agent.yaml`), so this needs no knowledge of the method that made the agents. Every
teammate generation and open-ended training method saves its teammate population as
`<run dir>/population/seed_<s>/` and, unless `LOG_POPULATION_XP: false`, writes its matrix to
`<run dir>/population_xp/seed_<s>/`.

    python -m evaluation.population_xp --agents_dir <run dir>/population/seed_0 --task overcooked-v1/cramped_room

Writes xp_matrix.{npz,csv,pdf}; entry [i, j] has agent i as agent_0 and agent j as agent_1, and the
diagonal is each agent's self-play return.

Several agents dirs (e.g. the egos of different methods and training seeds) give one matrix over all their
agents; the dirs may hold different architectures. `--both_seats` averages [i, j] and [j, i], for games
where the seat matters (Hanabi: agent_0 always moves first).

    python -m evaluation.population_xp --task hanabi --both_seats --out <dir> \
        --agents_dir <run a>/ego <run b>/ego --labels sp/seed_0 op/seed_0
"""
import dataclasses
import csv
import logging
import os

import jax
import numpy as np

from common.agent_loader_from_config import initialize_rl_agent_from_config
from common.plot_utils import plot_xp_matrix
from common.run_episodes import run_episodes
from common.save_load_utils import POPULATION_DIRNAME, load_agents_spec, save_population

log = logging.getLogger(__name__)

OUT_DIRNAME = "population_xp"
OUT_NAME = "xp_matrix"


def crossplay(policy, params, env, rng, num_eps, max_steps, policy_1=None, params_1=None):
    """params: pytree with leading dim N. Returns (N, N) mean returns; entry [i, j] has agent i as
    agent_0 and agent j as agent_1. With `policy_1`/`params_1` (leading dim M), agent j comes from that
    second set instead and the result is (N, M)."""
    if policy_1 is None:
        policy_1, params_1 = policy, params
    n = jax.tree.leaves(params)[0].shape[0]

    @jax.jit
    def row(row_rng, p0):
        def one(p1):
            outs = run_episodes(row_rng, env, p0, policy, p1, policy_1, max_steps, num_eps)
            return outs["returned_episode_returns"].mean()
        return jax.vmap(one)(params_1)

    rngs = jax.random.split(rng, n)
    rows = [np.asarray(row(rngs[i], jax.tree.map(lambda x, i=i: x[i], params))) for i in range(n)]
    return np.stack(rows)


def _scalar_fields(obj):
    items = vars(obj).items() if not dataclasses.is_dataclass(obj) else (
        (f.name, getattr(obj, f.name)) for f in dataclasses.fields(obj))
    return tuple(sorted((k, v) for k, v in items
                        if k not in ("parent", "name") and isinstance(v, (bool, int, float, str, type(None)))))


def _arch_key(policy, params):
    """Agents with equal keys can share one policy object: same policy class, same scalar settings on the
    policy and its network module, and the same parameter shapes."""
    shapes = tuple((jax.tree_util.keystr(k), x.shape[1:]) for k, x in jax.tree_util.tree_leaves_with_path(params))
    return type(policy), _scalar_fields(policy), _scalar_fields(policy.network), shapes


def load_agent_groups(agents_dirs, env, rng, dir_labels=None):
    """Loads several agents dirs and merges the ones with the same architecture.
    Returns (groups, labels): groups is a list of (policy, params, agent positions) where params has one
    leading axis over that group's agents and positions index into the overall agent order (dir order,
    then agent order within a dir). Labels: `dir_labels[d]` (+ `/<k>` when the dir holds several agents),
    else the dir's own labels."""
    groups, labels, start = {}, [], 0
    for d, agents_dir in enumerate(agents_dirs):
        spec = load_agents_spec(agents_dir)
        rng, init_rng = jax.random.split(rng)
        policy, params, _, _ = initialize_rl_agent_from_config(spec, f"agents{d}", env, init_rng)
        n = jax.tree.leaves(params)[0].shape[0]
        if dir_labels is not None:
            labels += [dir_labels[d]] if n == 1 else [f"{dir_labels[d]}/{k}" for k in range(n)]
        else:
            own = spec.get("labels") or [f"agent{k}" for k in range(n)]
            labels += [f"{os.path.basename(os.path.normpath(agents_dir))}/{lab}" for lab in own]
        key = _arch_key(policy, params)
        if key in groups:
            g_policy, g_params, g_pos = groups[key]
            groups[key] = (g_policy, jax.tree.map(lambda a, b: np.concatenate([a, b]), g_params, params),
                           g_pos + list(range(start, start + n)))
        else:
            groups[key] = (policy, jax.tree.map(np.asarray, params), list(range(start, start + n)))
        start += n
    return list(groups.values()), labels


def run_agents_xp(agents_dirs, env, max_steps, out_dir, num_eps=16, seed=0, dir_labels=None,
                  both_seats=False, title=None):
    """Plays every pair of agents across `agents_dirs` (any mix of architectures) and saves the matrix to
    `out_dir`. With `both_seats`, the saved matrix averages both seat orders, (M + M.T) / 2, and the
    per-seat matrix is kept as `xp_matrix_by_seat.npz`. Returns (matrix, labels)."""
    if dir_labels is not None and len(dir_labels) != len(agents_dirs):
        raise ValueError(f"Got {len(dir_labels)} labels for {len(agents_dirs)} agents dirs.")
    rng, init_rng = jax.random.split(jax.random.PRNGKey(seed))
    groups, labels = load_agent_groups(agents_dirs, env, init_rng, dir_labels)
    log.info(f"Computing XP matrix over {len(labels)} agents in {len(agents_dirs)} dirs ({len(groups)} architectures)")
    mat = np.zeros((len(labels), len(labels)))
    for a, (policy_a, params_a, pos_a) in enumerate(groups):
        for b, (policy_b, params_b, pos_b) in enumerate(groups):
            block_rng = jax.random.fold_in(rng, a * len(groups) + b)
            mat[np.ix_(pos_a, pos_b)] = crossplay(policy_a, params_a, env, block_rng, num_eps, max_steps,
                                                  policy_1=policy_b, params_1=params_b)
    title = title or "Agents XP"
    if both_seats:
        os.makedirs(out_dir, exist_ok=True)
        np.savez(os.path.join(out_dir, "xp_matrix_by_seat.npz"), matrix=mat, labels=np.array(labels))
        mat = (mat + mat.T) / 2
        title += " (seat-averaged)"
    save_xp_matrix(mat, labels, out_dir, title)
    return mat, labels


def save_xp_matrix(matrix, labels, out_dir, title):
    os.makedirs(out_dir, exist_ok=True)
    np.savez(os.path.join(out_dir, f"{OUT_NAME}.npz"), matrix=matrix, labels=np.array(labels))
    with open(os.path.join(out_dir, f"{OUT_NAME}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([""] + labels)
        for lab, r in zip(labels, matrix):
            w.writerow([lab] + [f"{v:.4f}" for v in r])
    plot_xp_matrix(matrix, "Agent 1", "Agent 0", title,
                   higher_is_better=True, savedir=out_dir, savename=OUT_NAME)


def default_out_dir(agents_dir):
    """<run>/population/seed_<s> -> <run>/population_xp/seed_<s>; any other dir -> <agents_dir>/xp."""
    agents_dir = os.path.normpath(agents_dir)
    parent, name = os.path.split(agents_dir)
    if os.path.basename(parent) == POPULATION_DIRNAME:
        return os.path.join(os.path.dirname(parent), OUT_DIRNAME, name)
    return os.path.join(agents_dir, "xp")


def run_population_xp(agents_dir, env, max_steps, out_dir=None, num_eps=16, seed=0,
                      wandb_logger=None, title=None):
    """Plays every pair of agents in `agents_dir` and saves the matrix to `out_dir`
    (default: `default_out_dir(agents_dir)`). Returns (matrix, labels)."""
    out_dir = out_dir or default_out_dir(agents_dir)
    spec = load_agents_spec(agents_dir)
    rng, init_rng = jax.random.split(jax.random.PRNGKey(seed))
    policy, params, _, _ = initialize_rl_agent_from_config(spec, "population", env, init_rng)
    n = jax.tree.leaves(params)[0].shape[0]
    labels = spec.get("labels") or [f"agent{i}" for i in range(n)]
    log.info(f"Computing population XP matrix for {agents_dir} ({n} agents)")
    mat = crossplay(policy, params, env, rng, num_eps, max_steps)
    title = title or f"Population XP ({os.path.basename(os.path.normpath(agents_dir))})"
    save_xp_matrix(mat, labels, out_dir, title)
    if wandb_logger is not None:
        wandb_logger.log_xp_matrix(f"PopulationXP/{os.path.basename(out_dir)}", mat,
                                   columns=labels, rows=labels)
    return mat, labels


def run_saved_population_xp(savedir, algorithm_config, env, wandb_logger=None):
    """Crossplay matrix of every `<savedir>/population/seed_<s>/` written by `save_population`, to
    `<savedir>/population_xp/seed_<s>/`. For scripts that save their population first and evaluate it
    later (open-ended training). `env` must be LogWrapper-wrapped. Returns the agents dirs evaluated."""
    pop_root = os.path.join(savedir, POPULATION_DIRNAME)
    if not os.path.isdir(pop_root):
        return []
    dirs = sorted(os.path.join(pop_root, d) for d in os.listdir(pop_root) if d.startswith("seed_"))
    for d in dirs:
        run_population_xp(d, env, algorithm_config["ROLLOUT_LENGTH"],
                          num_eps=algorithm_config.get("POPULATION_XP_EPISODES", 16),
                          seed=algorithm_config["TRAIN_SEED"], wandb_logger=wandb_logger,
                          title=f"{algorithm_config.get('ALG', '')} population XP ({os.path.basename(d)})")
    return dirs


def save_and_evaluate_population(savedir, params, policy, agent_config, env, config,
                                 labels=None, wandb_logger=None):
    """For teammate generation scripts: saves the ego's partner population (leading training-seed
    axis, see `save_population`) to `<savedir>/population/seed_<s>/` and, unless the algorithm config
    sets `LOG_POPULATION_XP: false`, its crossplay matrix to `<savedir>/population_xp/seed_<s>/`."""
    algorithm_config = config["algorithm"]
    init_params = policy.init_params(jax.random.PRNGKey(0))
    dirs = save_population(savedir, params, init_params, agent_config, labels)
    if algorithm_config.get("LOG_POPULATION_XP", True):
        for d in dirs:
            run_population_xp(d, env, algorithm_config["ROLLOUT_LENGTH"],
                              num_eps=algorithm_config.get("POPULATION_XP_EPISODES", 16),
                              seed=algorithm_config["TRAIN_SEED"], wandb_logger=wandb_logger,
                              title=f"{algorithm_config.get('ALG', '')} population XP ({os.path.basename(d)})")
    return dirs


if __name__ == "__main__":
    import argparse

    from omegaconf import OmegaConf

    from envs import make_env
    from envs.log_wrapper import LogWrapper

    logging.basicConfig(level=logging.INFO)
    ap = argparse.ArgumentParser()
    ap.add_argument("--agents_dir", required=True, nargs="+",
                    help="one or more folders written by save_agents/save_population/save_ego")
    ap.add_argument("--labels", nargs="+", help="one label per agents dir (several dirs only)")
    ap.add_argument("--both_seats", action="store_true", help="average both seat orders (several dirs only)")
    ap.add_argument("--task", required=True, help="e.g. overcooked-v1/cramped_room")
    ap.add_argument("--out", help="output dir (default: see default_out_dir; required for several dirs)")
    ap.add_argument("--episodes", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    task_yaml = os.path.join(os.path.dirname(__file__), "..", "teammate_generation", "configs", "task",
                             f"{args.task}.yaml")
    task = OmegaConf.to_container(OmegaConf.load(task_yaml), resolve=True)
    env = LogWrapper(make_env(task["ENV_NAME"], task["ENV_KWARGS"]))
    if len(args.agents_dir) == 1 and not args.labels and not args.both_seats:
        run_population_xp(args.agents_dir[0], env, task["ROLLOUT_LENGTH"], out_dir=args.out,
                          num_eps=args.episodes, seed=args.seed)
    else:
        if not args.out:
            ap.error("--out is required with several agents dirs, --labels or --both_seats")
        run_agents_xp(args.agents_dir, env, task["ROLLOUT_LENGTH"], args.out, num_eps=args.episodes,
                      seed=args.seed, dir_labels=args.labels, both_seats=args.both_seats)
