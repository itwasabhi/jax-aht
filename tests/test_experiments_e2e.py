import numpy as np


def test_save_ego_round_trip(tmp_path):
    import jax

    from agents.initialize_agents import initialize_mlp_agent, initialize_s5_agent
    from common.agent_loader_from_config import initialize_rl_agent_from_config
    from common.save_load_utils import load_ego_spec, save_ego
    from envs import make_env

    env = make_env("overcooked-v1", {"layout": "cramped_room"})
    for actor_type, cfg in (("mlp", {"ACTIVATION": "relu", "FC_HIDDEN_DIM": 32}),
                            ("s5", {"S5_D_MODEL": 16, "S5_SSM_SIZE": 16,
                                    "S5_ACTOR_CRITIC_HIDDEN_DIM": 32, "FC_N_LAYERS": 2})):
        spec = {**cfg, "actor_type": actor_type, "ENV_KWARGS": {"ignored": 1}}
        init = initialize_mlp_agent if actor_type == "mlp" else initialize_s5_agent
        _, init_params = init(spec, env, jax.random.PRNGKey(0))
        # (num_seeds=2, num_ego_train_seeds=3, ...) is flattened to 6 egos
        params = jax.tree.map(lambda x: np.broadcast_to(x, (2, 3) + x.shape), init_params)
        ego_dir = save_ego(str(tmp_path / actor_type), params, init_params, spec)
        loaded = load_ego_spec(ego_dir)
        assert loaded["actor_type"] == actor_type and loaded["num_egos"] == 6
        assert "ENV_KWARGS" not in loaded
        _, ego_params, ego_init, _ = initialize_rl_agent_from_config(
            loaded, "ego", env, jax.random.PRNGKey(1))
        assert jax.tree.structure(ego_params) == jax.tree.structure(ego_init)
        for leaf, ref in zip(jax.tree.leaves(ego_params), jax.tree.leaves(ego_init)):
            assert leaf.shape == (6,) + ref.shape


def test_teammate_paths_resolve_against_data_dir(tmp_path, monkeypatch):
    from common.save_load_utils import REPO_PATH, resolve_path

    monkeypatch.delenv("JAXAHT_DATA_DIR", raising=False)
    assert resolve_path("eval_teammates/x") == f"{REPO_PATH}/eval_teammates/x"
    monkeypatch.setenv("JAXAHT_DATA_DIR", str(tmp_path))
    assert resolve_path("eval_teammates/x") == f"{tmp_path}/eval_teammates/x"
    assert resolve_path("./val_teammates/y") == f"{tmp_path}/./val_teammates/y"
    assert resolve_path("/abs/eval_teammates/x") == "/abs/eval_teammates/x"


def test_download_datasets_for_task():
    from download_eval_data import DATA_FILES, datasets_for_task

    assert datasets_for_task("overcooked-v1/cramped_room") == [
        "overcooked-v1_teammates", "overcooked-v1_val_teammates"]
    assert datasets_for_task("lbf/lbf_7x7_nolevels")[0] == "lbf_teammates"
    assert datasets_for_task("mini-hanabi")[0] == "mini_hanabi_teammates"
    assert datasets_for_task("hanabi") == ["hanabi_teammates"]
    for task in ("lbf/lbf_12x12", "overcooked-v1/forced_coord"):
        assert set(datasets_for_task(task)) <= set(DATA_FILES)
