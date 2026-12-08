"""Crossplay matrix of a folder of agents, e.g. the partner population a teammate generation run trains
its ego against.

The folder is in the standard agents-dir format (`common.save_load_utils.save_agents`: `params` with one
leading agent axis + `agent.yaml`), so this needs no knowledge of the method that made the agents. Every
teammate generation method saves its population as `<run dir>/population/seed_<s>/` and, unless
`LOG_POPULATION_XP: false`, writes its matrix to `<run dir>/population_xp/seed_<s>/`.

    python -m evaluation.population_xp --agents_dir <run dir>/population/seed_0 --task overcooked-v1/cramped_room

Writes xp_matrix.{npz,csv,pdf}; entry [i, j] has agent i as agent_0 and agent j as agent_1, and the
diagonal is each agent's self-play return.
"""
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


def crossplay(policy, params, env, rng, num_eps, max_steps):
    """params: pytree with leading dim N. Returns (N, N) mean returns; entry [i, j] has agent i as
    agent_0 and agent j as agent_1."""
    n = jax.tree.leaves(params)[0].shape[0]

    @jax.jit
    def row(row_rng, p0):
        def one(p1):
            outs = run_episodes(row_rng, env, p0, policy, p1, policy, max_steps, num_eps)
            return outs["returned_episode_returns"].mean()
        return jax.vmap(one)(params)

    rngs = jax.random.split(rng, n)
    rows = [np.asarray(row(rngs[i], jax.tree.map(lambda x, i=i: x[i], params))) for i in range(n)]
    return np.stack(rows)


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
    ap.add_argument("--agents_dir", required=True, help="a folder written by save_agents/save_population")
    ap.add_argument("--task", required=True, help="e.g. overcooked-v1/cramped_room")
    ap.add_argument("--out", help="output dir (default: see default_out_dir)")
    ap.add_argument("--episodes", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    task_yaml = os.path.join(os.path.dirname(__file__), "..", "teammate_generation", "configs", "task",
                             f"{args.task}.yaml")
    task = OmegaConf.to_container(OmegaConf.load(task_yaml), resolve=True)
    env = LogWrapper(make_env(task["ENV_NAME"], task["ENV_KWARGS"]))
    run_population_xp(args.agents_dir, env, task["ROLLOUT_LENGTH"], out_dir=args.out,
                      num_eps=args.episodes, seed=args.seed)
