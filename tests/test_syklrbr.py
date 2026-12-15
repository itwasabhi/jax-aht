import jax
import jax.numpy as jnp
import numpy as np
import pytest

from agents.initialize_agents import initialize_mlp_agent
from envs import make_env
from envs.log_wrapper import LogWrapper
from teammate_generation.syklrbr import (
    make_syklr_train,
    sample_partner_indices,
    uniform_random_params,
)

MINI_HANABI = dict(num_agents=2, num_colors=3, num_ranks=3, hand_size=3, max_info_tokens=8,
                   max_life_tokens=3, num_cards_of_rank=[3, 2, 1])


@pytest.fixture(scope="module")
def env_and_policy():
    env = LogWrapper(make_env("hanabi", MINI_HANABI))
    policy, _ = initialize_mlp_agent({}, env, jax.random.PRNGKey(0))
    return env, policy


def test_klr_partners_are_level_below():
    n0 = 3
    for level_idx in range(4):
        idx = np.asarray(sample_partner_indices(jax.random.PRNGKey(level_idx), level_idx, 2000, n0, "klr"))
        if level_idx == 0:  # level 1 plays the k0 population, all of it
            assert set(idx) == set(range(n0))
        else:  # level k plays level k-1, which sits at pool index n0 + k - 2
            assert set(idx) == {n0 + level_idx - 1}


def test_cognitive_hierarchy_partners_cover_all_lower_levels():
    n0, level_idx = 2, 3  # learner for level 4: partners from k0, L1, L2, L3
    idx = np.asarray(sample_partner_indices(jax.random.PRNGKey(0), level_idx, 4000, n0, "cognitive_hierarchy"))
    assert set(idx) == set(range(n0 + level_idx))
    assert abs(np.isin(idx, range(n0)).mean() - 0.25) < 0.05  # level 0 drawn 1/4 of the time


def test_random_k0_is_uniform_over_legal_actions(env_and_policy):
    env, policy = env_and_policy
    params = uniform_random_params(policy, jax.random.PRNGKey(1))
    obs, state = env.reset(jax.random.PRNGKey(2))
    avail = env.get_avail_actions(state.env_state)["agent_0"].astype(jnp.float32)
    pi, _ = policy.network.apply(params, (obs["agent_0"], avail))
    probs = np.asarray(pi.probs)
    legal = np.asarray(avail) > 0
    np.testing.assert_allclose(probs[legal], 1.0 / legal.sum(), rtol=1e-5)
    assert probs[~legal].max() < 1e-6


@pytest.mark.parametrize("seat_random,num_updates,num_ckpts", [(True, 5, 3), (False, 5, 3), (True, 6, 5)])
def test_syklr_train_runs_and_stores_checkpoints(env_and_policy, seat_random, num_updates, num_ckpts):
    env, policy = env_and_policy
    config = dict(NUM_LEVELS=3, NUM_ENVS=8, ROLLOUT_LENGTH=16, NUM_MINIBATCHES=4, TOTAL_TIMESTEPS=8 * 16 * num_updates,
                  NUM_CHECKPOINTS=num_ckpts, PARTNER_MODE="klr", SEAT_RANDOMIZATION=seat_random, LR=1e-3,
                  UPDATE_EPOCHS=2, ANNEAL_LR=True, MAX_GRAD_NORM=0.5, GAMMA=0.99, GAE_LAMBDA=0.95,
                  CLIP_EPS=0.2, ENT_COEF=0.01, VF_COEF=0.5)
    k0 = jax.tree.map(lambda x: x[None], uniform_random_params(policy, jax.random.PRNGKey(3)))
    out = jax.jit(make_syklr_train(config, env, policy, n0=1))(jax.random.PRNGKey(4), k0)

    leaf = lambda t: jax.tree.leaves(t)[0]
    assert leaf(out["final_params"]).shape[0] == 3
    assert leaf(out["checkpoints"]).shape[:2] == (3, num_ckpts)
    assert out["metrics"]["returned_episode_returns"].shape == (num_updates, 3)
    # every checkpoint slot is filled and the last one is the final policy
    ckpts = out["checkpoints"]
    for c in range(num_ckpts):
        assert np.abs(np.asarray(leaf(ckpts)[:, c])).sum() > 0
    for a, b in zip(jax.tree.leaves(ckpts), jax.tree.leaves(out["final_params"])):
        np.testing.assert_allclose(np.asarray(a[:, -1]), np.asarray(b))
    # levels are trained from different initialisations
    assert not np.allclose(leaf(out["final_params"])[0], leaf(out["final_params"])[1])
