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
