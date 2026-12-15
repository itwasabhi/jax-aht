"""Plan-time access to the repo's per-task algorithm yaml configs."""

from pathlib import Path

from hydra import compose, initialize_config_dir

REPO = Path(__file__).resolve().parents[2]
CONFIG_DIRS = {
    "teammate_generation": REPO / "teammate_generation" / "configs",
    "open_ended_training": REPO / "open_ended_training" / "configs",
    "ego_agent_training": REPO / "ego_agent_training" / "configs",
    "marl": REPO / "marl" / "configs",
}


def check_algorithm_config(script: str, alg: str, task: str) -> None:
    """Raises if `<script>/configs/algorithm/<alg>/<task>.yaml` doesn't exist (fail at plan time, not in a job)."""
    path = CONFIG_DIRS[script] / "algorithm" / alg / f"{task}.yaml"
    if not path.exists():
        raise ValueError(f"No {alg} config for task '{task}': {path} does not exist.")


def load_algorithm_config(script: str, alg: str, task: str) -> dict:
    """The composed `algorithm` config (base + task yaml) that `<script>/run.py` would use."""
    check_algorithm_config(script, alg, task)
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIRS[script])):
        cfg = compose(overrides=[f"+algorithm={alg}/{task}"])
    return dict(cfg.algorithm)
