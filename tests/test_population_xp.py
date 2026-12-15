import jax
import numpy as np

from evaluation.population_xp import (
    default_out_dir,
    run_agents_xp,
    run_population_xp,
    save_and_evaluate_population,
)


def _env():
    from envs import make_env
    from envs.log_wrapper import LogWrapper

    return LogWrapper(make_env("overcooked-v1", {"layout": "cramped_room"}))


def _stack(params_list, lead):
    """Stack per-agent params and add leading dims, e.g. lead=(1, 2, 3) -> (seeds, pop, ckpt, ...)."""
    stacked = jax.tree.map(lambda *xs: np.stack(xs), *params_list)
    return jax.tree.map(lambda x: x.reshape(*lead, *x.shape[1:]), stacked)


def test_default_out_dir():
    assert default_out_dir("/r/population/seed_1") == "/r/population_xp/seed_1"
    assert default_out_dir("/r/population/seed_1/") == "/r/population_xp/seed_1"
    assert default_out_dir("/r/ego") == "/r/ego/xp"


def test_population_round_trip_and_xp(tmp_path):
    """A population with extra leading axes (like FCP's partners x checkpoints) is saved per training
    seed, flattened to one agent axis, and its XP matrix needs only the agents dir."""
    from agents.mlp_actor_critic_agent import MLPActorCriticPolicy
    from common.save_load_utils import load_agents_spec

    env = _env()
    policy = MLPActorCriticPolicy(env.action_space(env.agents[0]).n,
                                  env.observation_space(env.agents[0]).shape[0], fc_hidden_dim=16)
    params = _stack([policy.init_params(jax.random.PRNGKey(i)) for i in range(12)], (2, 2, 3))
    config = {"algorithm": {"ALG": "fcp", "TRAIN_SEED": 0, "ROLLOUT_LENGTH": 8, "POPULATION_XP_EPISODES": 1}}
    labels = [f"p{p}_c{c}" for p in range(2) for c in range(3)]

    dirs = save_and_evaluate_population(
        str(tmp_path), params, policy, {"actor_type": "mlp", "FC_HIDDEN_DIM": 16}, env, config, labels=labels)
    assert dirs == [str(tmp_path / "population" / f"seed_{s}") for s in (0, 1)]
    spec = load_agents_spec(dirs[1])
    assert spec["num_agents"] == 6 and spec["labels"] == labels
    for s in (0, 1):
        d = np.load(tmp_path / "population_xp" / f"seed_{s}" / "xp_matrix.npz")
        assert d["matrix"].shape == (6, 6) and [str(x) for x in d["labels"]] == labels
    assert (tmp_path / "population_xp" / "seed_0" / "xp_matrix.pdf").exists()

    # the same dir again, standalone: deterministic for a fixed seed
    mat, _ = run_population_xp(dirs[0], env, 8, out_dir=str(tmp_path / "again"), num_eps=1, seed=0)
    np.testing.assert_allclose(mat, np.load(tmp_path / "population_xp" / "seed_0" / "xp_matrix.npz")["matrix"])


def test_conditional_critic_population(tmp_path):
    from agents.mlp_actor_critic_agent import ActorWithConditionalCriticPolicy

    env = _env()
    pop = 3
    policy = ActorWithConditionalCriticPolicy(
        env.action_space(env.agents[0]).n, env.observation_space(env.agents[0]).shape[0], pop_size=pop)
    params = _stack([policy.init_params(jax.random.PRNGKey(i)) for i in range(pop)], (1, pop))
    config = {"algorithm": {"TRAIN_SEED": 0, "ROLLOUT_LENGTH": 8, "POPULATION_XP_EPISODES": 1}}
    save_and_evaluate_population(
        str(tmp_path), params, policy, {"actor_type": "actor_with_conditional_critic", "POP_SIZE": pop},
        env, config)
    d = np.load(tmp_path / "population_xp" / "seed_0" / "xp_matrix.npz")
    assert d["matrix"].shape == (pop, pop)
    assert [str(x) for x in d["labels"]] == ["agent0", "agent1", "agent2"]


def test_agents_xp_across_dirs_and_architectures(tmp_path):
    """Several agents dirs with different architectures give one matrix; dirs with the same architecture
    share a policy, and --both_seats averages the two seat orders."""
    from agents.mlp_actor_critic_agent import MLPActorCriticPolicy
    from common.save_load_utils import save_agents
    from evaluation.population_xp import load_agent_groups

    env = _env()
    dims = env.action_space(env.agents[0]).n, env.observation_space(env.agents[0]).shape[0]
    dirs = []
    for d, (hidden, n) in enumerate(((16, 1), (32, 2), (16, 1))):
        policy = MLPActorCriticPolicy(*dims, fc_hidden_dim=hidden)
        init = policy.init_params(jax.random.PRNGKey(0))
        params = _stack([policy.init_params(jax.random.PRNGKey(10 * d + i)) for i in range(n)], (n,))
        # TRAIN_SEED differs per dir, like egos of different replicates; it must not split groups
        dirs.append(save_agents(str(tmp_path / f"d{d}"), params, init,
                                {"actor_type": "mlp", "FC_HIDDEN_DIM": hidden, "TRAIN_SEED": d}))

    groups, labels = load_agent_groups(dirs, env, jax.random.PRNGKey(0), ["a/seed_0", "b/seed_0", "a/seed_1"])
    assert labels == ["a/seed_0", "b/seed_0/0", "b/seed_0/1", "a/seed_1"]
    assert sorted(pos for _, _, pos in groups) == [[0, 3], [1, 2]]

    out = tmp_path / "xp"
    mat, labels = run_agents_xp(dirs, env, 8, str(out), num_eps=1, dir_labels=["a/seed_0", "b/seed_0", "a/seed_1"],
                                both_seats=True)
    assert mat.shape == (4, 4)
    np.testing.assert_allclose(mat, mat.T)
    by_seat = np.load(out / "xp_matrix_by_seat.npz")["matrix"]
    np.testing.assert_allclose(mat, (by_seat + by_seat.T) / 2)
    saved = np.load(out / "xp_matrix.npz")
    np.testing.assert_allclose(saved["matrix"], mat)
    assert [str(x) for x in saved["labels"]] == labels
