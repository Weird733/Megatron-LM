# pylint: disable=duplicate-code
import logging
from dataclasses import asdict, is_dataclass
from functools import wraps
from typing import Any, Optional

logger = logging.getLogger(__name__)


def _to_dict(obj: Any) -> dict:
    """Convert dataclass / dict / normal object to plain dict."""
    if obj is None:
        return {}

    if isinstance(obj, dict):
        return dict(obj)

    if is_dataclass(obj):
        return asdict(obj)

    if hasattr(obj, "__dict__"):
        return {key: value for key, value in vars(obj).items() if not key.startswith("_")}

    return {}


def build_model_repatch_config(config: Any) -> dict:
    """Build model-side config for mindspeed.megatron_adaptor.repatch().

    Equivalent to:
        asdict(config.model)
    """
    return _to_dict(getattr(config, "model", None))


def build_bridge_control_repatch_config(config: Any) -> dict:
    """Build Bridge-side control flags for MindSpeed repatch.

    These fields come from Megatron-Bridge config, but MindSpeed repatch
    also needs them to adapt behavior.
    """
    dataset_config = getattr(config, "dataset", None)
    model_config = getattr(config, "model", None)

    return {
        "pack_sequences_in_batch": getattr(
            dataset_config,
            "pack_sequences_in_batch",
            False,
        ),
        "mtp_num_layers": getattr(
            model_config,
            "mtp_num_layers",
            None,
        ),
    }


def build_mindspeed_repatch_config(
    config: Any,
    extra_repatch_dict: Optional[dict] = None,
) -> dict:
    """Build final config dict passed to mindspeed.megatron_adaptor.repatch().

    Priority:
        config.model
            < Bridge control flags
            < extra_repatch_dict
    """
    model_repatch_config = build_model_repatch_config(config)
    bridge_control_config = build_bridge_control_repatch_config(config)

    repatch_config = {
        **model_repatch_config,
        **bridge_control_config,
    }

    if extra_repatch_dict:
        repatch_config.update(extra_repatch_dict)

    return repatch_config


def apply_mindspeed_repatch(
    config: Any,
    extra_repatch_dict: Optional[dict] = None,
) -> None:
    """Apply MindSpeed repatch before Megatron model parallel initialization."""
    try:
        from mindspeed.megatron_adaptor import repatch
    except ImportError:
        logger.debug("mindspeed.megatron_adaptor not available, skip repatch")
        return

    repatch_config = build_mindspeed_repatch_config(
        config=config,
        extra_repatch_dict=extra_repatch_dict,
    )

    logger.info("Applying MindSpeed repatch with config: %s", repatch_config)

    repatch(repatch_config)


def apply_mindspeed_args_patch(patch_dict: Optional[dict]) -> None:
    """Inject or override MindSpeed args by wrapping get_mindspeed_args()."""
    if not patch_dict:
        return

    try:
        import mindspeed.args_utils as ms_args_utils
    except ImportError:
        logger.debug("mindspeed.args_utils not available, skip args patch")
        return

    if not hasattr(ms_args_utils, "get_mindspeed_args"):
        logger.debug("get_mindspeed_args not found, skip args patch")
        return

    current_get_args = ms_args_utils.get_mindspeed_args

    if getattr(current_get_args, "_is_mindspeed_safe_get_args", False):
        current_get_args._patch_dict.update(patch_dict)
        logger.info(
            "Updated MindSpeed args patch dict: %s",
            current_get_args._patch_dict,
        )
        return

    orig_ms_get_args = current_get_args
    merged_patch_dict = dict(patch_dict)

    @wraps(orig_ms_get_args)
    def safe_ms_get_args():
        args = orig_ms_get_args()
        if args is not None:
            for key, value in safe_ms_get_args._patch_dict.items():
                setattr(args, key, value)
        return args

    safe_ms_get_args._is_mindspeed_safe_get_args = True
    safe_ms_get_args._patch_dict = merged_patch_dict
    safe_ms_get_args._orig_get_args = orig_ms_get_args

    ms_args_utils.get_mindspeed_args = safe_ms_get_args

    logger.info("Applied MindSpeed args patch: %s", merged_patch_dict)


def apply_mindspeed_patches(
    config: Any,
    args_patch_dict: Optional[dict] = None,
    extra_repatch_dict: Optional[dict] = None,
) -> None:
    """Unified entry for applying MindSpeed patches.

    Args:
        config:
            ConfigContainer or config-like object.

        args_patch_dict:
            Extra MindSpeed args injected by wrapping get_mindspeed_args().

        extra_repatch_dict:
            Extra fields passed directly to mindspeed.megatron_adaptor.repatch().
            It has the highest priority in repatch config.
    """
    if args_patch_dict:
        apply_mindspeed_args_patch(args_patch_dict)

    apply_mindspeed_repatch(
        config=config,
        extra_repatch_dict=extra_repatch_dict,
    )
