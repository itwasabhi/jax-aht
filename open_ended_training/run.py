"""Main entry point for running open-ended training algorithms."""

import hydra
import jax
from omegaconf import OmegaConf

from common.plot_utils import get_metric_names
from common.save_load_utils import save_ego
from common.wandb_visualizations import Logger
from envs import make_env
from envs.log_wrapper import LogWrapper
from evaluation.heldout_runner import log_heldout_metrics, run_heldout_evaluation
from evaluation.population_xp import run_saved_population_xp
from open_ended_training.cole import run_cole
from open_ended_training.open_ended_minimax import run_minimax
from open_ended_training.paired import run_paired
from open_ended_training.rotate import run_rotate
from open_ended_training.trajedi import run_trajedi

ALGORITHMS = {
    "rotate": run_rotate,
    "cole": run_cole,
    "open_ended_minimax": run_minimax,
    "paired": run_paired,
    "trajedi": run_trajedi,
}
# algorithms whose ego params have shape (num_seeds, num_oel_iters, ...): one ego per OEL iteration
EGO_PER_ITERATION = ("rotate", "open_ended_minimax")


@hydra.main(version_base=None, config_path="configs", config_name="base_config_oel")
def run_training(cfg):
    print(OmegaConf.to_yaml(cfg, resolve=True))
    wandb_logger = Logger(cfg)

    alg = cfg.algorithm["ALG"]
    if alg not in ALGORITHMS:
        raise NotImplementedError(f"Selected method '{alg}' not implemented.")
    ego_policy, final_ego_params, init_ego_params, ego_agent_config = ALGORITHMS[alg](
        cfg, wandb_logger
    )
    ego_as_2d = alg in EGO_PER_ITERATION

    # Standard ego output (<run dir>/ego), saved before evaluation so it survives eval failures.
    # For per-iteration egos, the ego is the one from the last open-ended iteration.
    savedir = hydra.core.hydra_config.HydraConfig.get().runtime.output_dir
    final_egos = (
        jax.tree.map(lambda x: x[:, -1], final_ego_params) if ego_as_2d else final_ego_params
    )
    save_ego(savedir, final_egos, init_ego_params, ego_agent_config)

    if cfg["run_heldout_eval"]:
        metric_names = get_metric_names(cfg["task"]["ENV_NAME"])
        eval_metrics, ego_names, heldout_names = run_heldout_evaluation(
            cfg, ego_policy, final_ego_params, init_ego_params, ego_as_2d=ego_as_2d
        )
        log_heldout_metrics(
            cfg,
            wandb_logger,
            eval_metrics,
            ego_names,
            heldout_names,
            metric_names,
            ego_as_2d=ego_as_2d,
        )

    # Crossplay matrix of the teammate population the method saved to <run dir>/population/, last so a
    # failure here costs neither the ego nor its eval. Two-agent crossplay only (no EGO_INDICES).
    algorithm_config = dict(cfg["algorithm"])
    if algorithm_config.get("LOG_POPULATION_XP", True) and algorithm_config.get("EGO_INDICES") is None:
        env = LogWrapper(make_env(algorithm_config["ENV_NAME"], algorithm_config["ENV_KWARGS"]))
        run_saved_population_xp(savedir, algorithm_config, env, wandb_logger=wandb_logger)

    wandb_logger.close()


if __name__ == "__main__":
    run_training()
