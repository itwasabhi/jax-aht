import os
import pickle
import orbax.checkpoint
from flax.training import orbax_utils
import jax
import jax.numpy as jnp
import numpy as np
from orbax.checkpoint import ArrayRestoreArgs, RestoreArgs

# suppress logging from orbax 
import logging
logger = logging.getLogger("absl")
logger.setLevel(logging.ERROR)

# compute path to repo root by using this file's path
REPO_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Relative checkpoint/weights paths in configs (e.g. eval_teammates/...) resolve against
# $JAXAHT_DATA_DIR, so the downloaded data can live outside the repo (e.g. on a cluster).
DATA_DIR_ENV = "JAXAHT_DATA_DIR"


def data_dir():
    """Root for relative checkpoint/weights paths: $JAXAHT_DATA_DIR, else the repo root."""
    return os.path.abspath(os.path.expanduser(os.environ.get(DATA_DIR_ENV) or REPO_PATH))


def resolve_path(path):
    """Absolute path for a checkpoint/weights path from a config (absolute paths are kept)."""
    return os.path.join(data_dir(), path)


def save_train_run(out, savedir, savename, overwrite=True):
    '''Save train run as orbax checkpoint.
    Orbax requires absolute paths, so we compute the absolute path to the repo root.
    If overwrite is True (default), an existing checkpoint at the same path is replaced.'''
    # determine whether savedir is relative or absolute
    if not os.path.isabs(savedir):
        savedir = os.path.join(REPO_PATH, savedir)
    if not os.path.exists(savedir):
        os.makedirs(savedir, exist_ok=True)
    savepath = os.path.join(savedir, savename)
    
    checkpointer = orbax.checkpoint.PyTreeCheckpointer()
    save_args = orbax_utils.save_args_from_target(out)
    
    # Save the checkpoint
    checkpointer.save(savepath, out, save_args=save_args, force=overwrite)
    return savepath


EGO_DIRNAME = "ego"
POPULATION_DIRNAME = "population"
AGENT_SPEC_FILE = "agent.yaml"
AGENT_PARAMS_NAME = "params"
_SPEC_RESERVED = ("path", "ckpt_key", "idx_list", "custom_loader")


def _spec_value(v):
    """(ok, plain python value) for the agent spec yaml; only scalars and lists of scalars are kept."""
    if isinstance(v, np.generic):
        v = v.item()
    if v is None or isinstance(v, (bool, int, float, str)):
        return True, v
    if isinstance(v, (list, tuple)) and all(isinstance(x, (bool, int, float, str)) for x in v):
        return True, list(v)
    return False, None


def _abs(path):
    return path if os.path.isabs(path) else os.path.join(REPO_PATH, path)


def save_agents(agents_dir, params, init_params, agent_config, labels=None):
    """Saves a set of agents of one architecture in the standard agents-dir format.

    `<agents_dir>/params` holds `{"final_params": params}` with ONE leading axis of agents (any leading
    axes of `params` beyond `init_params`' shapes are flattened into it, row-major). `agent.yaml` is the
    agent config that rebuilds the network with `initialize_rl_agent_from_config`: `actor_type` plus the
    scalar keys of `agent_config` (S5 sizes, ACTIVATION, POP_SIZE, ...), `num_agents`, and optionally one
    label per agent. Load it back with `load_agents_spec(agents_dir)`. Returns the agents dir.
    """
    import yaml

    assert "actor_type" in agent_config, "agent_config must include 'actor_type'."
    params = jax.tree.map(
        lambda x, y: np.asarray(x).reshape((-1,) + tuple(np.shape(y))), params, init_params
    )
    num_agents = int(jax.tree.leaves(params)[0].shape[0])
    if labels is not None and len(labels) != num_agents:
        raise ValueError(f"Got {len(labels)} labels for {num_agents} agents.")
    agents_dir = _abs(agents_dir)
    save_train_run({"final_params": params}, agents_dir, savename=AGENT_PARAMS_NAME)

    spec = {}
    for k, v in agent_config.items():
        ok, v = _spec_value(v)
        if ok and k not in _SPEC_RESERVED:
            spec[k] = v
    spec.update(ckpt_key="final_params", idx_list=None, num_agents=num_agents)
    if labels is not None:
        spec["labels"] = [str(x) for x in labels]
    with open(os.path.join(agents_dir, AGENT_SPEC_FILE), "w") as f:
        yaml.safe_dump(spec, f, sort_keys=True)
    return agents_dir


def load_agents_spec(agents_dir):
    """Agent config (for `initialize_rl_agent_from_config`) of agents saved by `save_agents`."""
    import yaml

    agents_dir = resolve_path(agents_dir)
    with open(os.path.join(agents_dir, AGENT_SPEC_FILE)) as f:
        spec = yaml.safe_load(f)
    spec["path"] = os.path.join(agents_dir, AGENT_PARAMS_NAME)
    return spec


def save_ego(savedir, ego_params, init_ego_params, agent_config):
    """Saves an ego in the standard format every training script outputs: `<savedir>/ego/` (see
    `save_agents`). Load it back with `load_ego_spec(<savedir>/ego)`. Returns the ego dir."""
    return save_agents(os.path.join(_abs(savedir), EGO_DIRNAME), ego_params, init_ego_params, agent_config)


load_ego_spec = load_agents_spec


def save_population(savedir, params, init_params, agent_config, labels=None):
    """Saves the partner population a teammate generation run trains its ego against, one agents dir
    per training seed: `<savedir>/population/seed_<s>/` (see `save_agents`).

    `params` has a leading training-seed axis, then any population axes (flattened into one agent axis,
    e.g. FCP's (partners, checkpoints)). `labels` names the agents of one seed. Returns the dirs.
    """
    num_seeds = jax.tree.leaves(params)[0].shape[0]
    return [
        save_agents(os.path.join(_abs(savedir), POPULATION_DIRNAME, f"seed_{s}"),
                    jax.tree.map(lambda x, s=s: x[s], params), init_params, agent_config, labels)
        for s in range(num_seeds)
    ]


def save_intermediate_populations(out, savedir, alg):
    '''Save only the intermediate (per-checkpoint) agents of a teammate generation run,
    so they persist even when the full saved_train_run is deleted after logging.
    Returns (savepath, subtree).'''
    if alg == "fcp":
        subtree = {"checkpoints": out["checkpoints"]}
    elif alg == "comedi":
        subtree = {
            "checkpoints_conf": out["checkpoints_conf"],
            "final_params_conf": out["final_params_conf"],  # slot 0 is the warmup agent
        }
    elif alg == "syklrbr":
        subtree = {
            "checkpoints": out["checkpoints"],  # (num_seeds, num_levels, num_ckpts, ...)
            "final_params": out["final_params"],  # (num_seeds, num_levels, ...): levels 1..K
            "k0_params": out["k0_params"],  # (num_seeds, n0, ...): level 0
        }
    else:
        raise ValueError(f"Unknown algorithm {alg}")
    return save_train_run(subtree, savedir, savename="intermediate_populations"), subtree

def load_checkpoints(path, ckpt_key="checkpoints", custom_loader_cfg: dict=None):
    '''Load checkpoints from orbax checkpoint.
    Orbax requires absolute paths, so we compute the absolute path to the repo root.'''
    if custom_loader_cfg is None:
        # Restore only `ckpt_key`: training runs also store metrics that can be many GB (e.g. the
        # overcooked comedi heldout teammates: ~7 GB of metrics for ~10 MB of params).
        try:
            return _load_partial(path, ckpt_key)
        except Exception as exc:  # e.g. a checkpoint whose root is not a dict
            logger.warning(f"Partial restore of '{ckpt_key}' from {path} failed ({exc}); restoring the full checkpoint.")
            restored = load_train_run(path)
            return restored[ckpt_key]
    elif custom_loader_cfg["name"] == "open_ended":
        # Open-ended loader needs the full checkpoint
        restored = load_train_run(path)
        partner_out, ego_out = restored
        out = ego_out if custom_loader_cfg["type"] == "ego" else partner_out
        if ckpt_key == "final_buffer":
            return out["final_buffer"]["params"]
        else:
            return out[ckpt_key]
    elif custom_loader_cfg["name"] == "partial_load":
        return _load_partial(path, ckpt_key)
    elif custom_loader_cfg["name"] == "fcp":
        # FCP saves checkpoints with shape
        #   (NUM_SEEDS, PARTNER_POP_SIZE, NUM_CHECKPOINTS, ...)
        # Reshape to the (NUM_SEEDS, FCP_POP_SIZE, ...) layout that
        # AgentPopulation expects, where FCP_POP_SIZE = PARTNER_POP_SIZE *
        # NUM_CHECKPOINTS. Mirrors get_fcp_population in
        # teammate_generation/fcp.py so a saved FCP run can be reused as a
        # partner pool by ego_agent_training/run.py.
        restored = load_train_run(path)
        ckpts = restored[ckpt_key]
        return jax.tree.map(
            lambda x: x.reshape(x.shape[0], x.shape[1] * x.shape[2], *x.shape[3:]),
            ckpts,
        )
    else:
        raise ValueError(f"Invalid custom loader name: {custom_loader_cfg['name']}")

def _load_partial(path, ckpt_key):
    '''Load only a single top-level key from an orbax checkpoint, avoiding OOM
    from loading the entire pytree (e.g. skipping metrics).'''
    path = resolve_path(path)

    checkpointer = orbax.checkpoint.PyTreeCheckpointer()
    cpu_sharding = jax.sharding.SingleDeviceSharding(jax.devices('cpu')[0])
    meta = checkpointer.metadata(path)

    if ckpt_key not in meta:
        raise KeyError(f"Key '{ckpt_key}' not found in checkpoint. Available keys: {list(meta.keys())}")

    subtree_meta = meta[ckpt_key]
    item = {ckpt_key: jax.tree.map(
        lambda m: np.empty(m.shape, dtype=m.dtype) if hasattr(m, 'shape') else m,
        subtree_meta,
    )}
    transforms = {ckpt_key: orbax.checkpoint.Transform()}
    restore_args = {ckpt_key: jax.tree.map(
        lambda _: orbax.checkpoint.ArrayRestoreArgs(sharding=cpu_sharding),
        subtree_meta,
    )}

    restored = checkpointer.restore(path, item=item, transforms=transforms, restore_args=restore_args)
    return restored[ckpt_key]

def load_train_run(path):
    '''Load checkpoints from orbax checkpoint. 
    Orbax requires absolute paths, so we compute the absolute path to the repo root.'''
    path = resolve_path(path)
    # load the checkpoint
    checkpointer = orbax.checkpoint.PyTreeCheckpointer()
    def _restore_with_numpy_args():
        metadata = checkpointer.metadata(path)

        def _mk_restore_args(leaf):
            if hasattr(leaf, "shape") and hasattr(leaf, "dtype"):
                return ArrayRestoreArgs(restore_type=np.ndarray)
            return RestoreArgs()

        restore_args = jax.tree_util.tree_map(_mk_restore_args, metadata.tree)
        return checkpointer.restore(path, restore_args=restore_args)

    force_cpu_restore = (
        os.environ.get("JAX_AHT_FORCE_CPU_RESTORE", "0") == "1"
        or os.environ.get("JAX_PLATFORMS", "").lower() == "cpu"
    )

    if force_cpu_restore:
        restored = _restore_with_numpy_args()
    else:
        try:
            restored = checkpointer.restore(path)
        except Exception as exc:
            msg = str(exc)
            recoverable = (
                "sharding passed to deserialization" in msg
                or "Device cuda:0 was not found in jax.local_devices()" in msg
            )
            if not recoverable:
                raise
            restored = _restore_with_numpy_args()
    # convert pytree leaves from np arrays to jax arrays
    restored = jax.tree_util.tree_map(
        lambda x: jnp.array(x) if isinstance(x, np.ndarray) else x,
        restored
    )
    return restored

def save_train_run_as_pickle(out, savedir, savename):
    if not os.path.exists(savedir):
        os.makedirs(savedir, exist_ok=True)
        
    savepath = f"{savedir}/{savename}.pkl"
    with open(savepath, "wb") as f:
        pickle.dump(out, f)
    return savepath

def load_checkpoints_from_pickle(path, ckpt_key="checkpoints"):
    out = load_train_run_from_pickle(path)
    return out[ckpt_key]

def load_train_run_from_pickle(path):
    with open(resolve_path(path), "rb") as f:
        out = pickle.load(f)
    return out