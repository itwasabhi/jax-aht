import csv
import json

import numpy as np
import pytest
from babydag import Plan

from experiments_e2e.recipes import RECIPES


def test_fcp_recipe_stages(tmp_path):
    plan = Plan(tmp_path, seed=3)
    final = RECIPES["fcp"](plan.scope("fcp"), "overcooked-v1/cramped_room")
    stages = {s.name: s for s in plan.stages}
    assert set(stages) == {"fcp:partners", "fcp:ego"}
    assert stages["fcp:ego"].deps == ["fcp:partners"]
    assert final.names == ["fcp:ego"]
    # the ego reads the partner stage's output dir
    assert f"{plan.dir('fcp', 'partners')}/saved_train_run" in stages["fcp:ego"].cmds[0]


def test_pipeline_seed_changes_training_seeds(tmp_path):
    cmds = []
    for seed in (0, 1):
        plan = Plan(tmp_path / str(seed), seed=seed)
        RECIPES["fcp"](plan.scope("fcp"), "overcooked-v1/cramped_room")
        cmds.append(plan.stages[0].cmds[0].split("TRAIN_SEED=")[1])
    assert cmds[0] != cmds[1]


def test_baseline_replicates_and_eval(tmp_path):
    from babydag.cli import build_plan

    from experiments_e2e.baseline import Baseline

    plan = build_plan(Baseline, {"num_seeds": 2, "methods": ["fcp"]}, seed=0, root=tmp_path)
    stages = {s.name: s for s in plan.stages}
    assert set(stages) == {"eval_data", "analysis"} | {
        f"fcp:seed_{i}:{st}" for i in (0, 1) for st in ("partners", "ego", "eval")}
    assert "download_eval_data.py --task overcooked-v1/cramped_room" in stages["eval_data"].cmds[0]
    # each replicate is its own chain with its own seeds; eval waits on its ego and the data
    assert stages["fcp:seed_1:eval"].deps == ["fcp:seed_1:ego", "eval_data"]
    assert "run_heldout_eval=false" in stages["fcp:seed_0:ego"].cmds[0]
    eval_cmd = stages["fcp:seed_0:eval"].cmds[0]
    assert "evaluation/run.py --config-name heldout_ego task=overcooked-v1/cramped_room" in eval_cmd
    assert f"ego_agent.spec={plan.dir('fcp', 'seed_0', 'ego')}/ego" in eval_cmd
    seeds = [stages[f"fcp:seed_{i}:partners"].cmds[0].split("TRAIN_SEED=")[1] for i in (0, 1)]
    assert seeds[0] != seeds[1]
    assert stages["analysis"].deps == ["fcp:seed_0:eval", "fcp:seed_1:eval"]
    assert f"--out {plan.dir('results')}" in stages["analysis"].cmds[0]

    plan = build_plan(Baseline, {"download_data": False, "methods": ["fcp"], "num_seeds": 1},
                      seed=0, root=tmp_path)
    assert {s.name for s in plan.stages} == {
        "fcp:seed_0:partners", "fcp:seed_0:ego", "fcp:seed_0:eval", "analysis"}


def test_baseline_default_methods(tmp_path):
    from babydag.cli import build_plan

    from experiments_e2e.baseline import Baseline

    plan = build_plan(Baseline, {}, seed=0, root=tmp_path)
    stages = {s.name: s for s in plan.stages}
    assert plan.dir() == str(tmp_path / "Baseline" / "baseline_cramped_room_0")
    population = ("fcp", "brdiv", "lbrdiv", "comedi")
    open_ended = ("cole", "trajedi", "rotate", "paired", "open_ended_minimax")
    assert sorted(population + open_ended) == sorted(Baseline.methods)  # the default runs every AHT baseline
    assert set(Baseline.methods) <= set(RECIPES)
    for m in population:
        assert {f"{m}:seed_0:{st}" for st in ("partners", "ego", "eval")} <= set(stages)
    for m in open_ended:
        assert {f"{m}:seed_0:train", f"{m}:seed_0:eval"} <= set(stages)
        assert stages[f"{m}:seed_0:eval"].deps == [f"{m}:seed_0:train", "eval_data"]
        assert f"ego_agent.spec={plan.dir(m, 'seed_0', 'train')}/ego" in stages[f"{m}:seed_0:eval"].cmds[0]
    assert stages["analysis"].deps == [
        f"{m}:seed_{i}:eval" for m in population + open_ended for i in range(3)]

    # another task gets its own dir, so it can't pick up this task's finished stages
    other = build_plan(Baseline, {"task": "overcooked-v1/forced_coord"}, seed=0, root=tmp_path)
    assert other.dir() != plan.dir()
    assert f"--methods {','.join(population + open_ended)}" in stages["analysis"].cmds[0]

    with pytest.raises(ValueError, match="Unknown methods"):
        build_plan(Baseline, {"methods": ["nope"]}, seed=0, root=tmp_path)


def test_comedi_recipe_loads_confederates(tmp_path):
    plan = Plan(tmp_path, seed=0)
    RECIPES["comedi"](plan.scope("comedi"), "overcooked-v1/cramped_room")
    stages = {s.name: s for s in plan.stages}
    assert "algorithm=comedi/overcooked-v1/cramped_room train_ego=false" in stages["comedi:partners"].cmds[0]
    ego_cmd = stages["comedi:ego"].cmds[0]
    p = "algorithm.partner_agent.ippo"
    for part in (f"{p}.path={plan.dir('comedi', 'partners')}/saved_train_run",
                 f"{p}.actor_type=actor_with_conditional_critic", f"{p}.ckpt_key=final_params_conf",
                 f"{p}.idx_list=null", f"+{p}.POP_SIZE=10"):
        assert part in ego_cmd


def test_syklrbr_zsc_plan(tmp_path):
    from babydag.cli import build_plan

    from experiments_e2e.syklrbr_zsc import SyKLRBRZSC

    plan = build_plan(SyKLRBRZSC, {"num_seeds": 2}, seed=0, root=tmp_path)
    stages = {s.name: s for s in plan.stages}
    assert plan.dir() == str(tmp_path / "SyKLRBR" / "zsc_hanabi_0")
    for i in (0, 1):
        for m in ("sp", "op"):
            assert {f"{m}:seed_{i}:train", f"{m}:seed_{i}:eval"} <= set(stages)
        for m in ("syklrbr", "syklrbr_ch", "syklrbr_ippo_k0"):
            assert stages[f"{m}:seed_{i}:ego"].deps == [f"{m}:seed_{i}:partners"]
            assert stages[f"{m}:seed_{i}:eval"].deps == [f"{m}:seed_{i}:ego", "eval_data"]
    assert "marl/run.py task=hanabi" in stages["sp:seed_0:train"].cmds[0]
    assert "algorithm=ippo/hanabi " in stages["sp:seed_0:train"].cmds[0]
    assert "algorithm=ippo/hanabi-otherplay " in stages["op:seed_0:train"].cmds[0]
    assert "algorithm=syklrbr/hanabi " in stages["syklrbr:seed_0:partners"].cmds[0]
    assert "algorithm=syklrbr/hanabi-ch " in stages["syklrbr_ch:seed_0:partners"].cmds[0]
    assert "algorithm=syklrbr/hanabi-ippo-k0 " in stages["syklrbr_ippo_k0:seed_0:partners"].cmds[0]
    # the BR ego loads the levels saved by the partners stage, with the levels' architecture
    ego_cmd = stages["syklrbr:seed_0:ego"].cmds[0]
    assert f"ippo.path={plan.dir('syklrbr', 'seed_0', 'partners')}/population/seed_0/params" in ego_cmd
    assert "ippo.actor_type=mlp" in ego_cmd and "+algorithm.partner_agent.ippo.FC_HIDDEN_DIM=512" in ego_cmd

    zsc = stages["zsc"]
    assert len(zsc.deps) == 10 and "syklrbr_ch:seed_1:ego" in zsc.deps and "sp:seed_0:train" in zsc.deps
    assert "evaluation.population_xp --task hanabi --both_seats" in zsc.cmds[0]
    assert f"{plan.dir('op', 'seed_1', 'train')}/ego" in zsc.cmds[0]
    assert f"{plan.dir('syklrbr', 'seed_0', 'ego')}/ego" in zsc.cmds[0]
    assert "--labels sp/seed_0 sp/seed_1 op/seed_0" in zsc.cmds[0]
    assert f"zsc_analysis {plan.dir('results', 'zsc')}" in zsc.cmds[1]
    # the results README is written last so it can show the ZSC section too
    assert "zsc" in stages["analysis"].deps and "op:seed_1:eval" in stages["analysis"].deps


def test_zsc_analysis_on_synthetic_matrix(tmp_path):
    from experiments_e2e.zsc_analysis import analyze, method_matrix, pair_scores, parse_labels

    labels = ["a/seed_0", "a/seed_1", "b/seed_0", "b/seed_1/0", "b/seed_1/1"]
    m = np.array([[10, 2, 5, 5, 5],
                  [2, 12, 5, 5, 5],
                  [5, 5, 20, 8, 8],
                  [5, 5, 8, 18, 30],
                  [5, 5, 8, 30, 16]], dtype=float)
    methods, reps = parse_labels(labels)
    scores = pair_scores(m, methods, reps)
    np.testing.assert_array_equal(scores["a"]["sp"], [10, 12])
    np.testing.assert_array_equal(scores["a"]["cross_seed"], [2])
    np.testing.assert_array_equal(scores["b"]["cross_seed"], [8, 8])  # same-seed egos (30) are not ZSC pairs
    assert scores["a"]["cross_method"].size == 6 and set(scores["b"]["cross_method"]) == {5}
    names, mm = method_matrix(m, methods)
    assert names == ["a", "b"] and mm[0, 1] == 5 and mm[0, 0] == 2

    np.savez(tmp_path / "xp_matrix.npz", matrix=m, labels=np.array(labels))
    analyze(tmp_path)
    for f in ("README.md", "zsc_summary.csv", "zsc_summary.md", "zsc_bars.png", "method_matrix.csv",
              "method_matrix.png", "agent_matrix.png"):
        assert (tmp_path / f).exists(), f
    assert "![](zsc_bars.png)" in (tmp_path / "README.md").read_text()
    rows = {r["method"]: r for r in csv.DictReader(open(tmp_path / "zsc_summary.csv"))}
    assert float(rows["a"]["sp_mean"]) == pytest.approx(11)
    assert float(rows["b"]["cross_method_mean"]) == pytest.approx(5)


def test_open_ended_recipe(tmp_path):
    plan = Plan(tmp_path, seed=0)
    final = RECIPES["cole"](plan.scope("cole"), "overcooked-v1/cramped_room")
    (stage,) = plan.stages
    assert stage.name == "cole:train" and final.value == plan.dir("cole", "train")
    assert "open_ended_training/run.py" in stage.cmds[0]
    assert "algorithm=cole/overcooked-v1/cramped_room run_heldout_eval=false" in stage.cmds[0]
    with pytest.raises(ValueError, match="No cole config"):
        RECIPES["cole"](Plan(tmp_path, seed=0), "overcooked-v1/no_such_layout")


def test_analysis_on_synthetic_results(tmp_path):
    from experiments_e2e.baseline_analysis import analyze

    partners = ["a (0)", "b"]
    rng = np.random.default_rng(0)
    data = {}
    for m, n_egos in (("fcp", 2), ("cole", 1)):
        for s in range(2):
            d = tmp_path / m / f"seed_{s}" / "eval"
            d.mkdir(parents=True)
            x = rng.uniform(0, 1, (n_egos, len(partners), 4, 2))
            data[(m, s)] = x
            (d / "heldout_eval_metrics").mkdir()
            (d / "heldout_eval_info.json").write_text(json.dumps(
                {"heldout_names": partners, "task": "overcooked-v1/cramped_room", "normalized": True}))
    (tmp_path / "cole" / "seed_2").mkdir()  # an unfinished replicate

    def loader(path):
        m, s = path.parts[-4], int(path.parts[-3].split("_")[1])
        return {"base_return": data[(m, s)], "returned_episode_returns": data[(m, s)]}

    out = analyze(tmp_path, methods=["fcp", "cole"], loader=loader)
    for f in ("README.md", "summary.csv", "summary.md", "per_partner.csv",
              "aggregate_base_return.png", "per_partner_heatmap_base_return.png",
              "performance_profile_base_return.png", "per_seed_base_return.png"):
        assert (out / f).exists(), f
    rows = {(r["method"], r["metric"]): r for r in csv.DictReader(open(out / "summary.csv"))}
    fcp_mean = np.concatenate([data[("fcp", s)] for s in (0, 1)]).mean()
    assert float(rows[("fcp", "base_return")]["mean"]) == pytest.approx(fcp_mean)
    assert rows[("cole", "base_return")]["num_egos"] == "2"
    assert rows[("cole", "base_return")]["missing_replicates"] == "seed_2"
    assert "a (0)" in (out / "per_partner.csv").read_text()
    assert "Zero-shot coordination" not in (out / "README.md").read_text()

    # with ZSC results next to it, the README shows them too
    (out / "zsc").mkdir()
    (out / "zsc" / "zsc_summary.md").write_text("| method | SP |\n|---|---|\n| fcp | 1.0 |\n")
    out = analyze(tmp_path, methods=["fcp", "cole"], loader=loader)
    readme = (out / "README.md").read_text()
    assert "Zero-shot coordination" in readme and "![](zsc/zsc_bars.png)" in readme and "| fcp | 1.0 |" in readme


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
        assert loaded["actor_type"] == actor_type and loaded["num_agents"] == 6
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
