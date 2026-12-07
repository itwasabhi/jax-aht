"""Crossplay matrix between the intermediate agents produced during teammate generation
(FCP partner checkpoints, CoMeDi per-iteration checkpoints).

Called automatically from teammate_generation/{fcp,CoMeDi}.py, or offline on a run dir:
    python -m evaluation.intermediate_xp --run_dir <hydra output dir> --alg fcp|comedi --task <task name>
"""
import csv
import logging
import os

import jax
import jax.numpy as jnp
import numpy as np

from common.plot_utils import plot_xp_matrix
from common.run_episodes import run_episodes

log = logging.getLogger(__name__)


def _flatten_agents(alg, intermediate, num_seeds):
    """Returns (params, labels) per seed, where params has leading dim N (agents)."""
    per_seed = []
    for s in range(num_seeds):
        if alg == "fcp":
            ckpts = jax.tree.map(lambda x: x[s], intermediate["checkpoints"])  # (pop, ckpt, ...)
            pop, n_ckpt = jax.tree.leaves(ckpts)[0].shape[:2]
            flat = jax.tree.map(lambda x: x.reshape(pop * n_ckpt, *x.shape[2:]), ckpts)
            labels = [f"p{p}_c{c}" for p in range(pop) for c in range(n_ckpt)]
        elif alg == "comedi":
            ckpts = jax.tree.map(lambda x: x[s], intermediate["checkpoints_conf"])  # (iters, ckpt, ...)
            iters, n_ckpt = jax.tree.leaves(ckpts)[0].shape[:2]
            flat = jax.tree.map(lambda x: x.reshape(iters * n_ckpt, *x.shape[2:]), ckpts)
            labels = [f"iter{i + 1}_c{c}" for i in range(iters) for c in range(n_ckpt)]
            # the warmup IPPO agent is slot 0 of the final pool
            warmup = jax.tree.map(lambda x: x[s][:1], intermediate["final_params_conf"])
            flat = jax.tree.map(lambda w, f: jnp.concatenate([w, f], axis=0), warmup, flat)
            labels = ["iter0_warmup"] + labels
        else:
            raise ValueError(f"Unknown algorithm {alg}")
        # unfilled checkpoint slots are zero-initialised; drop them
        nonzero = np.asarray(
            sum(jnp.abs(x).reshape(x.shape[0], -1).sum(axis=1) for x in jax.tree.leaves(flat))
        ) > 0
        keep = np.nonzero(nonzero)[0]
        flat = jax.tree.map(lambda x: x[keep], flat)
        per_seed.append((flat, [labels[i] for i in keep]))
    return per_seed


def intermediate_crossplay(policy, params, env, rng, num_eps, max_steps):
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
    rows = [np.asarray(row(rngs[i], jax.tree.map(lambda x: x[i], params))) for i in range(n)]
    return np.stack(rows)


def save_xp_matrix(matrix, labels, savedir, name):
    os.makedirs(savedir, exist_ok=True)
    np.savez(os.path.join(savedir, f"{name}.npz"), matrix=matrix, labels=np.array(labels))
    with open(os.path.join(savedir, f"{name}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([""] + labels)
        for lab, r in zip(labels, matrix):
            w.writerow([lab] + [f"{v:.4f}" for v in r])
    plot_xp_matrix(matrix, "Agent 1", "Agent 0", f"Intermediate XP ({name})",
                   higher_is_better=True, savedir=savedir, savename=name)


def run_intermediate_xp(alg, intermediate, policy, env, config, savedir, wandb_logger=None):
    """Compute and save one XP matrix per training seed under <savedir>/intermediate_xp."""
    algorithm_config = config["algorithm"]
    num_eps = algorithm_config.get("INTERMEDIATE_XP_EPISODES", 16)
    num_seeds = algorithm_config["NUM_SEEDS"]
    outdir = os.path.join(savedir, "intermediate_xp")
    rng = jax.random.PRNGKey(algorithm_config["TRAIN_SEED"])
    for s, (params, labels) in enumerate(_flatten_agents(alg, intermediate, num_seeds)):
        log.info(f"Computing intermediate XP matrix for seed {s} ({len(labels)} agents)")
        mat = intermediate_crossplay(policy, params, env, jax.random.fold_in(rng, s),
                                     num_eps, algorithm_config["ROLLOUT_LENGTH"])
        save_xp_matrix(mat, labels, outdir, f"xp_matrix_seed{s}")
        if wandb_logger is not None:
            wandb_logger.log_xp_matrix(f"IntermediateXP/seed{s}", mat, columns=labels, rows=labels)
    return outdir


if __name__ == "__main__":
    import argparse
    from agents.mlp_actor_critic_agent import ActorWithConditionalCriticPolicy, MLPActorCriticPolicy
    from common.save_load_utils import load_train_run
    from envs import make_env
    from envs.log_wrapper import LogWrapper
    from hydra import compose, initialize

    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--alg", required=True, choices=["fcp", "comedi"])
    ap.add_argument("--task", required=True, help="e.g. overcooked-v1/cramped_room")
    args = ap.parse_args()

    with initialize(config_path="../teammate_generation/configs", version_base=None):
        cfg = compose("base_config_teammate", overrides=[f"task={args.task}", f"algorithm={args.alg}"])
    env = LogWrapper(make_env(cfg["algorithm"]["ENV_NAME"], cfg["algorithm"]["ENV_KWARGS"]))
    a_dim = env.action_space(env.agents[1]).n
    o_dim = env.observation_space(env.agents[1]).shape[0]
    if args.alg == "fcp":
        pol = MLPActorCriticPolicy(a_dim, o_dim, activation=cfg["algorithm"].get("ACTIVATION", "tanh"))
    else:
        pol = ActorWithConditionalCriticPolicy(a_dim, o_dim, pop_size=cfg["algorithm"]["PARTNER_POP_SIZE"],
                                               activation=cfg["algorithm"].get("ACTIVATION", "tanh"))
    inter = load_train_run(os.path.join(args.run_dir, "intermediate_populations"))
    run_intermediate_xp(args.alg, inter, pol, env, cfg, args.run_dir)
