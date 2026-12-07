"""Main entry point for running ego agent training algorithms against a fixed partner population."""

import hydra
from omegaconf import OmegaConf

from common.plot_utils import get_metric_names
from common.save_load_utils import save_ego
from common.wandb_visualizations import Logger
from ego_agent_training.liam_ego import run_ego_training as run_ego_liam_training
from ego_agent_training.meliba_ego import run_ego_training as run_ego_meliba_training
from ego_agent_training.ppo_br import run_br_training
from ego_agent_training.ppo_ego import run_ego_training as run_ego_ppo_training
from evaluation.heldout_runner import log_heldout_metrics, run_heldout_evaluation

ALGORITHMS = {
    "ppo_ego": run_ego_ppo_training,
    "ppo_br": run_br_training,
    "liam_ego": run_ego_liam_training,
    "meliba_ego": run_ego_meliba_training,
}


@hydra.main(version_base=None, config_path="configs", config_name="base_config_ego")
def run_training(cfg):
    """Runs the ego agent training against a fixed partner population."""
    print(OmegaConf.to_yaml(cfg, resolve=True))
    wandb_logger = Logger(cfg)

    alg = cfg["algorithm"]["ALG"]
    if alg not in ALGORITHMS:
        raise NotImplementedError(f"Selected method '{alg}' not implemented.")
    ego_params, ego_policy, init_ego_params, ego_agent_config = ALGORITHMS[alg](
        cfg, wandb_logger
    )

    # Standard ego output (<run dir>/ego), saved before evaluation so it survives eval failures.
    savedir = hydra.core.hydra_config.HydraConfig.get().runtime.output_dir
    save_ego(savedir, ego_params, init_ego_params, ego_agent_config)

    if cfg["run_heldout_eval"]:
        metric_names = get_metric_names(cfg["ENV_NAME"])
        eval_metrics, ego_names, heldout_names = run_heldout_evaluation(
            cfg, ego_policy, ego_params, init_ego_params, ego_as_2d=False
        )
        log_heldout_metrics(
            cfg,
            wandb_logger,
            eval_metrics,
            ego_names,
            heldout_names,
            metric_names,
            ego_as_2d=False,
        )

    # Cleanup
    wandb_logger.close()


if __name__ == "__main__":
    run_training()
