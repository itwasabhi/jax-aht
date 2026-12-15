"""Synchronous k-level reasoning with a best response (SyKLRBR).
Cui, Hu, Pineda, Brown & Foerster, "K-level Reasoning for Zero-Shot Coordination in Hanabi", NeurIPS 2021.

K-level reasoning (KLR) builds a hierarchy of policies:
    level 0 (k0)  -- a fixed base population (uniform random in the paper),
    level k       -- a best response (PPO) to level k-1.
SyKLR trains every level *synchronously*: all K learners update at the same time, and on every update
level k plays with the *current* parameters of level k-1 instead of waiting for it to converge.
The "BR" in SyKLRBR is a best response to the whole hierarchy. Here that role is played by the standard
ego training stage of `teammate_generation/run.py`: the levels are returned as the teammate population
and the ego is trained as a best response to all of them (see `EGO_POP_*` in the config).

Options for the base population (`K0.TYPE`):
    random -- a single uniform-random policy over legal actions (the paper's level 0).
    ippo   -- an FCP-style population of independently seeded IPPO self-play agents, trained first
              (`K0.POP_SIZE` agents, optionally with all `K0.NUM_CHECKPOINTS` checkpoints of each).
    saved  -- an agents dir in the standard format (e.g. `<fcp run>/population/seed_0`), see
              `common.save_load_utils.save_agents`. Must be an MLP with the same architecture.

How level k picks a partner (`PARTNER_MODE`):
    klr                 -- always level k-1 (k0 members uniformly for level 1).
    cognitive_hierarchy -- a level drawn uniformly from {0, ..., k-1} each episode.

The learner's seat is drawn uniformly per episode (`SEAT_RANDOMIZATION`), because a level is used in
*both* seats: it learns as one player and is the partner of the level above it. This matters for Hanabi,
where seat 0 always moves first.

Limitations: MLP actors only (no recurrent levels); two-player environments only.

Command to run SyKLRBR on Hanabi (levels + BR ego + heldout eval):
python teammate_generation/run.py algorithm=syklrbr/hanabi task=hanabi label=syklrbr

Quick smoke test on mini-Hanabi, levels only:
python teammate_generation/run.py algorithm=syklrbr/mini-hanabi task=mini-hanabi label=debug \
    train_ego=false run_heldout_eval=false logger.mode=disabled algorithm.TOTAL_TIMESTEPS=1e5
"""

import logging
import os
import shutil
import time

import hydra
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.training.train_state import TrainState

from agents.initialize_agents import initialize_mlp_agent
from agents.population_interface import AgentPopulation
from common.agent_loader_from_config import initialize_rl_agent_from_config
from common.plot_utils import get_metric_names
from common.save_load_utils import (
    load_agents_spec,
    save_agents,
    save_intermediate_populations,
    save_train_run,
)
from envs import make_env
from envs.log_wrapper import LogWrapper
from evaluation.population_xp import run_population_xp, save_and_evaluate_population
from marl.ippo import make_train as make_ippo_train
from marl.ppo_utils import Transition

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

ACTOR_HEAD = "Dense_2"  # final actor layer of agents.mlp_actor_critic.ActorCritic


# ---------------------------------------------------------------------------
# Level-0 (k0) population
# ---------------------------------------------------------------------------
def uniform_random_params(policy, rng):
    """MLP params whose actor head is all zeros: the logits are constant, so after the network masks
    unavailable actions the policy is uniform over legal actions. Using the same MLP class for k0 keeps
    the whole hierarchy one homogeneous population."""
    params = policy.init_params(rng)

    def zero_head(path, x):
        keys = [getattr(p, "key", None) for p in path]
        return jnp.zeros_like(x) if ACTOR_HEAD in keys else x

    head = jax.tree.leaves(params["params"][ACTOR_HEAD])
    assert any(x.shape[-1] == policy.action_dim for x in head), "Unexpected MLP actor-head layout."
    return jax.tree_util.tree_map_with_path(zero_head, params)


def _check_same_arch(params, ref_params, what):
    ref = jax.tree.map(lambda x: x.shape, ref_params)
    got = jax.tree.map(lambda x: x.shape[1:], params)
    if jax.tree.structure(ref) != jax.tree.structure(got) or ref != got:
        raise ValueError(
            f"{what} must use the same MLP architecture as the SyKLRBR levels "
            f"(check ACTIVATION / FC_HIDDEN_DIM). Expected {ref}, got {got}."
        )


def build_k0_population(algorithm_config, env, policy, rng, wandb_logger):
    """Returns (k0_params with shape (num_seeds, n0, ...), labels)."""
    k0_cfg = algorithm_config["K0"]
    k0_type = k0_cfg["TYPE"]
    num_seeds = algorithm_config["NUM_SEEDS"]
    ref_params = policy.init_params(jax.random.PRNGKey(0))
    broadcast = lambda p: jax.tree.map(lambda x: jnp.broadcast_to(x, (num_seeds,) + x.shape), p)

    if k0_type == "random":
        params = jax.tree.map(lambda x: x[None], uniform_random_params(policy, rng))
        return broadcast(params), ["k0_random"]

    if k0_type == "saved":
        spec = load_agents_spec(k0_cfg["PATH"])
        if spec["actor_type"] != "mlp":
            raise ValueError(f"K0.PATH must hold MLP agents, got actor_type={spec['actor_type']}.")
        _, params, _, _ = initialize_rl_agent_from_config(spec, "k0", env, rng)
        _check_same_arch(params, ref_params, "K0.PATH agents")
        n0 = jax.tree.leaves(params)[0].shape[0]
        labels = spec.get("labels") or [f"k0_{i}" for i in range(n0)]
        return broadcast(params), [f"k0_{lab}" for lab in labels]

    if k0_type == "ippo":
        # Same PPO hyperparameters and network as the levels unless overridden inside K0.
        ippo_config = {**algorithm_config, **k0_cfg, "ACTOR_TYPE": "mlp"}
        pop_size, num_ckpts = k0_cfg["POP_SIZE"], ippo_config["NUM_CHECKPOINTS"]
        train_one = make_ippo_train(ippo_config, env, logger=wandb_logger)

        def train_pop(seed_rng):
            return jax.vmap(train_one)(jax.random.split(seed_rng, pop_size))

        log.info(f"Training k0 IPPO population ({pop_size} agents x {num_seeds} seeds)...")
        start = time.time()
        out = jax.jit(jax.vmap(train_pop))(jax.random.split(rng, num_seeds))
        log.info(f"k0 IPPO population took {time.time() - start:.2f} seconds.")
        if k0_cfg.get("USE_CHECKPOINTS", True):  # FCP-style: every checkpoint of every agent
            params = jax.tree.map(
                lambda x: x.reshape((num_seeds, pop_size * num_ckpts) + x.shape[3:]), out["checkpoints"]
            )
            labels = [f"k0_p{p}_c{c}" for p in range(pop_size) for c in range(num_ckpts)]
        else:
            params = out["final_params"]
            labels = [f"k0_p{p}" for p in range(pop_size)]
        return params, labels

    raise ValueError(f"Unknown K0.TYPE '{k0_type}' (expected random, ippo or saved).")


# ---------------------------------------------------------------------------
# Synchronous KLR training
# ---------------------------------------------------------------------------
def sample_partner_indices(rng, level_idx, n, n0, partner_mode):
    """Pool indices of n partners for the learner of level `level_idx + 1`, where the pool is
    [k0 members (n0), level 1, ..., level K]. k0 members are drawn uniformly."""
    lvl_rng, mem_rng = jax.random.split(rng)
    if partner_mode == "klr":
        partner_level = jnp.full((n,), level_idx)
    else:  # cognitive hierarchy: uniform over all lower levels
        partner_level = jax.random.randint(lvl_rng, (n,), 0, level_idx + 1)
    k0_member = jax.random.randint(mem_rng, (n,), 0, n0)
    return jnp.where(partner_level == 0, k0_member, n0 + partner_level - 1)


def make_syklr_train(config, env, policy, n0):
    """Returns train(rng, k0_params) for one seed. k0_params has shape (n0, ...)."""
    assert env.num_agents == 2, "SyKLRBR assumes exactly 2 agents."
    num_levels = config["NUM_LEVELS"]
    num_envs = config["NUM_ENVS"]
    rollout_len = config["ROLLOUT_LENGTH"]
    num_minibatches = config["NUM_MINIBATCHES"]
    num_updates = int(config["TOTAL_TIMESTEPS"] // rollout_len // num_envs)
    num_ckpts = config["NUM_CHECKPOINTS"]
    partner_mode = config.get("PARTNER_MODE", "klr")
    seat_random = config.get("SEAT_RANDOMIZATION", True)
    assert num_updates > 0, "TOTAL_TIMESTEPS is smaller than one rollout (ROLLOUT_LENGTH * NUM_ENVS)."
    assert (num_envs * rollout_len) % num_minibatches == 0, "NUM_MINIBATCHES must divide NUM_ENVS * ROLLOUT_LENGTH."
    assert partner_mode in ("klr", "cognitive_hierarchy"), f"Unknown PARTNER_MODE '{partner_mode}'."

    pool_size = n0 + num_levels
    env_idx = jnp.arange(num_envs)
    progress_interval = max(1, num_updates // 20)
    assert num_updates >= num_ckpts, f"Need at least NUM_CHECKPOINTS={num_ckpts} updates, got {num_updates}."
    # Checkpoint at evenly spaced updates (1-indexed); the last one is always the final policy.
    ckpt_steps = jnp.round(jnp.linspace(1, num_updates, num_ckpts)).astype(jnp.int32)

    def lr_schedule(count):
        frac = 1.0 - (count // (num_minibatches * config["UPDATE_EPOCHS"])) / num_updates
        return config["LR"] * frac

    tx = optax.chain(
        optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
        optax.adam(lr_schedule if config["ANNEAL_LR"] else config["LR"], eps=1e-5),
    )

    def sample_partners(rng, level_idx, n):
        return sample_partner_indices(rng, level_idx, n, n0, partner_mode)

    def sample_seats(rng, n):
        if seat_random:
            return jax.random.randint(rng, (n,), 0, 2)
        return jnp.zeros((n,), dtype=jnp.int32)

    def by_seat(seat, x0, x1):
        """Picks x0 where the learner sits in seat 0, else x1 (x has a leading env axis)."""
        mask = (seat == 0).reshape((-1,) + (1,) * (x0.ndim - 1))
        return jnp.where(mask, x0, x1)

    def pool_actions(pool, partner_idx, obs, avail, rng):
        """Every pool member acts in every env and each env keeps its own partner's action. Costs
        pool_size forward passes over the envs, but avoids a per-env copy of the partner's params."""
        def member_actions(params, member_rng):
            pi, _ = policy.network.apply(params, (obs, avail))
            return pi.sample(seed=member_rng)

        actions = jax.vmap(member_actions)(pool, jax.random.split(rng, pool_size))  # (pool_size, num_envs)
        return actions[partner_idx, env_idx]

    def learner_update(train_state, runner, pool, level_idx, rng):
        """One PPO update (rollout + epochs) for a single learner against the frozen pool."""

        def _env_step(carry, _):
            env_state, obs, seat, partner_idx, rng = carry
            rng, act_rng, partner_rng, step_rng, resample_rng, seat_rng = jax.random.split(rng, 6)

            avail = jax.vmap(env.get_avail_actions)(env_state.env_state)
            av0, av1 = avail["agent_0"].astype(jnp.float32), avail["agent_1"].astype(jnp.float32)
            obs0, obs1 = obs["agent_0"], obs["agent_1"]
            ego_obs, partner_obs = by_seat(seat, obs0, obs1), by_seat(seat, obs1, obs0)
            ego_av, partner_av = by_seat(seat, av0, av1), by_seat(seat, av1, av0)

            pi, value = policy.network.apply(train_state.params, (ego_obs, ego_av))
            action = pi.sample(seed=act_rng)
            log_prob = pi.log_prob(action)

            partner_action = pool_actions(pool, partner_idx, partner_obs, partner_av, partner_rng)
            env_act = {
                "agent_0": by_seat(seat, action, partner_action),
                "agent_1": by_seat(seat, partner_action, action),
            }
            obs_next, env_state_next, reward, done, info = jax.vmap(env.step)(
                jax.random.split(step_rng, num_envs), env_state, env_act
            )
            info_ego = jax.tree.map(lambda x: x[env_idx, seat], info)
            transition = Transition(
                done=by_seat(seat, done["agent_0"], done["agent_1"]),
                action=action,
                value=value,
                reward=by_seat(seat, reward["agent_0"], reward["agent_1"]),
                log_prob=log_prob,
                obs=ego_obs,
                info=info_ego,
                avail_actions=ego_av,
            )
            # New episode (the env auto-resets): draw a new partner and seat.
            ended = done["__all__"]
            partner_idx = jnp.where(ended, sample_partners(resample_rng, level_idx, num_envs), partner_idx)
            seat = jnp.where(ended, sample_seats(seat_rng, num_envs), seat)
            return (env_state_next, obs_next, seat, partner_idx, rng), transition

        env_state, obs, seat, partner_idx = runner
        rng, rollout_rng, perm_rng = jax.random.split(rng, 3)
        (env_state, obs, seat, partner_idx, _), traj = jax.lax.scan(
            _env_step, (env_state, obs, seat, partner_idx, rollout_rng), None, rollout_len
        )

        # GAE
        avail = jax.vmap(env.get_avail_actions)(env_state.env_state)
        last_obs = by_seat(seat, obs["agent_0"], obs["agent_1"])
        last_av = by_seat(seat, avail["agent_0"], avail["agent_1"]).astype(jnp.float32)
        _, last_val = policy.network.apply(train_state.params, (last_obs, last_av))

        def _gae(carry, t):
            gae, next_value = carry
            delta = t.reward + config["GAMMA"] * next_value * (1 - t.done) - t.value
            gae = delta + config["GAMMA"] * config["GAE_LAMBDA"] * (1 - t.done) * gae
            return (gae, t.value), gae

        _, advantages = jax.lax.scan(_gae, (jnp.zeros_like(last_val), last_val), traj, reverse=True, unroll=16)
        targets = advantages + traj.value

        # PPO epochs over flattened (time x env) minibatches; MLP policies need no time structure.
        batch = (traj.obs, traj.avail_actions, traj.action, traj.log_prob, traj.value, advantages, targets)
        batch = jax.tree.map(lambda x: x.reshape((rollout_len * num_envs,) + x.shape[2:]), batch)

        def _loss_fn(params, mb):
            obs_b, av_b, act_b, old_logp, old_val, gae, target = mb
            pi, value = policy.network.apply(params, (obs_b, av_b))
            log_prob = pi.log_prob(act_b)
            value_clipped = old_val + (value - old_val).clip(-config["CLIP_EPS"], config["CLIP_EPS"])
            value_loss = jnp.maximum(jnp.square(value - target), jnp.square(value_clipped - target)).mean()
            ratio = jnp.exp(log_prob - old_logp)
            gae = (gae - gae.mean()) / (gae.std() + 1e-8)
            pg_loss = -jnp.minimum(
                ratio * gae, jnp.clip(ratio, 1.0 - config["CLIP_EPS"], 1.0 + config["CLIP_EPS"]) * gae
            ).mean()
            entropy = pi.entropy().mean()
            total = pg_loss + config["VF_COEF"] * value_loss - config["ENT_COEF"] * entropy
            return total, (value_loss, pg_loss, entropy)

        def _update_minibatch(ts, mb):
            (_, aux), grads = jax.value_and_grad(_loss_fn, has_aux=True)(ts.params, mb)
            return ts.apply_gradients(grads=grads), aux

        def _update_epoch(carry, _):
            ts, rng = carry
            rng, perm = jax.random.split(rng)
            idx = jax.random.permutation(perm, rollout_len * num_envs)
            minibatches = jax.tree.map(
                lambda x: x[idx].reshape((num_minibatches, -1) + x.shape[1:]), batch
            )
            ts, aux = jax.lax.scan(_update_minibatch, ts, minibatches)
            return (ts, rng), aux

        (train_state, _), (value_loss, pg_loss, entropy) = jax.lax.scan(
            _update_epoch, (train_state, perm_rng), None, config["UPDATE_EPOCHS"]
        )

        mask = traj.info["returned_episode"]
        n_eps = mask.sum()
        metric = {
            k: jnp.where(mask, v, 0.0).sum() / jnp.maximum(n_eps, 1)
            for k, v in traj.info.items()
            if k != "returned_episode"
        }
        metric.update(
            returned_episode=n_eps.astype(jnp.float32),
            value_loss=value_loss.mean(),
            actor_loss=pg_loss.mean(),
            entropy_loss=entropy.mean(),
        )
        return train_state, (env_state, obs, seat, partner_idx), metric

    def _print_progress(step, returns):
        rets = " ".join(f"L{k + 1}={float(r):.3f}" for k, r in enumerate(np.asarray(returns)))
        print(f"[syklrbr] update {int(step)}/{num_updates} returns: {rets}")

    def train(rng, k0_params):
        level_ids = jnp.arange(num_levels)
        rng, init_rng, reset_rng, partner_rng, seat_rng = jax.random.split(rng, 5)

        init_params = jax.vmap(policy.init_params)(jax.random.split(init_rng, num_levels))
        train_states = jax.vmap(lambda p: TrainState.create(apply_fn=policy.network.apply, params=p, tx=tx))(
            init_params
        )

        def init_runner(reset_rng, partner_rng, seat_rng, level_idx):
            obs, env_state = jax.vmap(env.reset)(jax.random.split(reset_rng, num_envs))
            return (
                env_state,
                obs,
                sample_seats(seat_rng, num_envs),
                sample_partners(partner_rng, level_idx, num_envs),
            )

        split_k = lambda r: jax.random.split(r, num_levels)
        runners = jax.vmap(init_runner)(split_k(reset_rng), split_k(partner_rng), split_k(seat_rng), level_ids)

        def _sync_step(carry, _):
            train_states, runners, ckpts, ckpt_idx, update_step, rng = carry
            rng, step_rng = jax.random.split(rng)
            # Every learner sees the same snapshot of the hierarchy: [k0, level 1, ..., level K].
            pool = jax.tree.map(lambda a, b: jnp.concatenate([a, b]), k0_params, train_states.params)
            train_states, runners, metric = jax.vmap(learner_update, in_axes=(0, 0, None, 0, 0))(
                train_states, runners, pool, level_ids, split_k(step_rng)
            )
            update_step = update_step + 1

            ckpts, ckpt_idx = jax.lax.cond(
                update_step == ckpt_steps[jnp.minimum(ckpt_idx, num_ckpts - 1)],
                lambda a: (
                    jax.tree.map(lambda c, p: c.at[:, a[1]].set(p), a[0], train_states.params),
                    a[1] + 1,
                ),
                lambda a: a,
                (ckpts, ckpt_idx),
            )
            jax.lax.cond(
                jnp.logical_or(update_step % progress_interval == 0, update_step == num_updates),
                lambda a: jax.debug.callback(_print_progress, *a),
                lambda a: None,
                (update_step, metric["returned_episode_returns"]),
            )
            metric["update_steps"] = jnp.full((num_levels,), update_step)
            return (train_states, runners, ckpts, ckpt_idx, update_step, rng), metric

        ckpts = jax.tree.map(lambda x: jnp.zeros((num_levels, num_ckpts) + x.shape[1:], x.dtype), init_params)
        carry = (train_states, runners, ckpts, 0, 0, rng)
        (train_states, _, ckpts, _, _, _), metrics = jax.lax.scan(_sync_step, carry, None, num_updates)
        return {
            "final_params": train_states.params,  # (K, ...)
            "checkpoints": ckpts,  # (K, NUM_CHECKPOINTS, ...)
            "metrics": metrics,  # leaves (NUM_UPDATES, K)
        }

    return train


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def get_ego_population(algorithm_config, out, k0_labels):
    """The population the BR (ego) is trained against: levels 1..K, optionally with every checkpoint
    of each level and/or the k0 population. Returns (params (num_seeds, pop, ...), labels)."""
    num_levels = algorithm_config["NUM_LEVELS"]
    num_seeds = algorithm_config["NUM_SEEDS"]
    if algorithm_config.get("EGO_POP_USE_CHECKPOINTS", False):
        num_ckpts = algorithm_config["NUM_CHECKPOINTS"]
        params = jax.tree.map(
            lambda x: x.reshape((num_seeds, num_levels * num_ckpts) + x.shape[3:]), out["checkpoints"]
        )
        labels = [f"L{k + 1}_c{c}" for k in range(num_levels) for c in range(num_ckpts)]
    else:
        params = out["final_params"]
        labels = [f"L{k + 1}" for k in range(num_levels)]
    if algorithm_config.get("EGO_POP_INCLUDE_K0", False):
        params = jax.tree.map(lambda a, b: jnp.concatenate([a, b], axis=1), out["k0_params"], params)
        labels = list(k0_labels) + labels
    return params, labels


def run_syklrbr(config, wandb_logger):
    algorithm_config = config["algorithm"]
    env = LogWrapper(make_env(algorithm_config["ENV_NAME"], algorithm_config["ENV_KWARGS"]))

    rng = jax.random.PRNGKey(algorithm_config["TRAIN_SEED"])
    rng, k0_rng = jax.random.split(rng)
    seed_rngs = jax.random.split(rng, algorithm_config["NUM_SEEDS"])
    policy, _ = initialize_mlp_agent(algorithm_config, env, jax.random.PRNGKey(0))

    k0_params, k0_labels = build_k0_population(algorithm_config, env, policy, k0_rng, wandb_logger)
    n0 = jax.tree.leaves(k0_params)[0].shape[1]
    log.info(
        f"SyKLRBR: k0={algorithm_config['K0']['TYPE']} ({n0} agents), {algorithm_config['NUM_LEVELS']} levels, "
        f"partner mode={algorithm_config.get('PARTNER_MODE', 'klr')}"
    )

    start = time.time()
    train_fn = jax.jit(jax.vmap(make_syklr_train(algorithm_config, env, policy, n0)))
    out = train_fn(seed_rngs, k0_params)
    out["k0_params"] = k0_params
    log.info(f"Training SyKLR levels took {time.time() - start:.2f} seconds.")

    # Save first so the levels survive even if evaluation/logging fails.
    savedir = hydra.core.hydra_config.HydraConfig.get().runtime.output_dir
    out_savepath = save_train_run(out, savedir, savename="saved_train_run")
    if config["local_logger"].get("save_intermediate_pops", True):
        save_intermediate_populations(out, savedir, "syklrbr")

    agent_config = {
        "actor_type": "mlp",
        "ACTIVATION": algorithm_config.get("ACTIVATION", "tanh"),
        "FC_HIDDEN_DIM": algorithm_config.get("FC_HIDDEN_DIM", 64),
    }
    if algorithm_config.get("LOG_POPULATION_XP", True):
        save_and_evaluate_hierarchy(savedir, out, k0_labels, policy, agent_config, env, config, wandb_logger)

    ego_params, ego_labels = get_ego_population(algorithm_config, out, k0_labels)
    save_and_evaluate_population(
        savedir, ego_params, policy, agent_config, env, config, labels=ego_labels, wandb_logger=wandb_logger
    )
    log_metrics(config, out, wandb_logger, out_savepath)

    partner_population = AgentPopulation(pop_size=len(ego_labels), policy_cls=policy)
    return ego_params, partner_population


def save_and_evaluate_hierarchy(savedir, out, k0_labels, policy, agent_config, env, config, wandb_logger):
    """Crossplay of the full hierarchy [k0, L1..LK]: the signature of KLR is high return between
    adjacent levels (k, k+1). Saved to <savedir>/hierarchy/seed_<s> and <savedir>/hierarchy_xp/seed_<s>."""
    algorithm_config = config["algorithm"]
    init_params = policy.init_params(jax.random.PRNGKey(0))
    labels = list(k0_labels) + [f"L{k + 1}" for k in range(algorithm_config["NUM_LEVELS"])]
    for s in range(algorithm_config["NUM_SEEDS"]):
        params = jax.tree.map(
            lambda a, b, s=s: jnp.concatenate([a[s], b[s]]), out["k0_params"], out["final_params"]
        )
        agents_dir = save_agents(os.path.join(savedir, "hierarchy", f"seed_{s}"), params, init_params,
                                 agent_config, labels)
        run_population_xp(
            agents_dir, env, algorithm_config["ROLLOUT_LENGTH"],
            out_dir=os.path.join(savedir, "hierarchy_xp", f"seed_{s}"),
            num_eps=algorithm_config.get("POPULATION_XP_EPISODES", 16),
            seed=algorithm_config["TRAIN_SEED"], wandb_logger=wandb_logger,
            title=f"SyKLRBR hierarchy XP (seed {s})",
        )


def log_metrics(config, out, logger, out_savepath):
    """Per-level training curves (averaged over seeds), logged as Train/Level<k>_<stat>."""
    metric_names = set(get_metric_names(config["ENV_NAME"])) | {"value_loss", "actor_loss", "entropy_loss"}
    metrics = jax.device_get(out["metrics"])  # leaves (num_seeds, num_updates, K)
    num_updates, num_levels = metrics["returned_episode_returns"].shape[1:]
    stride = max(1, num_updates // config["algorithm"].get("LOG_MAX_POINTS", 2000))
    means = {k: np.mean(np.asarray(v), axis=0) for k, v in metrics.items() if k in metric_names}

    for step in range(0, num_updates, stride):
        for name, data in means.items():
            for k in range(num_levels):
                logger.log_item(f"Train/Level{k + 1}_{name}", data[step, k], train_step=step)
        logger.commit()

    if config["logger"]["log_train_out"]:
        logger.log_artifact(name="saved_train_run", path=out_savepath, type_name="train_run")
    if not config["local_logger"]["save_train_out"]:
        shutil.rmtree(out_savepath)
