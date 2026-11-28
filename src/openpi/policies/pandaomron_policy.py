"""Map PandaOmron LeRobot observations and controller actions to and from π0.5."""

import numpy as np

from openpi import transforms

# The dataset stores base, mode, arm, gripper. The policy predicts arm, gripper, base, mode.
_ACTION_ORDER = (5, 6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 4)
_DATASET_ORDER = np.argsort(_ACTION_ORDER)
_CAMERAS = {
    "base_0_rgb": "robot0_agentview_left",
    "left_wrist_0_rgb": "robot0_eye_in_hand",
    "right_wrist_0_rgb": "robot0_agentview_right",
}


def _image(value):
    """Convert a LeRobot CHW float image or an HWC byte image to HWC bytes.

    Returns:
        A uint8 RGB array.
    """
    image = np.asarray(value)
    if image.ndim != 3:
        raise ValueError(f"Expected an RGB image, got shape {image.shape}")
    if image.shape[-1] != 3 and image.shape[0] == 3:
        image = image.transpose(1, 2, 0)
    if image.shape[-1] != 3:
        raise ValueError(f"Expected three color channels, got shape {image.shape}")
    if np.issubdtype(image.dtype, np.floating):
        return np.rint(image.clip(0, 1) * 255).astype(np.uint8)
    if image.dtype != np.uint8:
        raise ValueError(f"Expected float or uint8 pixels, got {image.dtype}")
    return image


def inputs(data: dict) -> dict:
    """Pack one dataset frame or inference observation for π0.5.

    Args:
        data: Named camera images, state, instruction, and optional action chunk.

    Returns:
        Model inputs with all three camera slots enabled.
    """
    state = np.asarray(data["observation.state"], dtype=np.float32)
    if state.shape != (16,):
        raise ValueError(f"Expected a 16-value PandaOmron state, got {state.shape}")
    result = {
        "state": state,
        "image": {slot: _image(data[f"observation.images.{camera}"]) for slot, camera in _CAMERAS.items()},
        "image_mask": dict.fromkeys(_CAMERAS, np.True_),
        "prompt": data["prompt"],
    }
    if "action" in data:
        action = np.asarray(data["action"], dtype=np.float32)
        if action.shape[-1] != 12:
            raise ValueError(f"Expected 12 PandaOmron action values, got {action.shape}")
        result["actions"] = action[..., _ACTION_ORDER]
    return result


def outputs(data: dict) -> dict:
    """Restore the dataset's controller order and discard model padding.

    Args:
        data: Predictions after action unnormalization.

    Returns:
        A twelve-dimensional action chunk in PandaOmron dataset order.
    """
    return {"actions": np.asarray(data["actions"])[..., _DATASET_ORDER]}


def transform_group(_model_config) -> transforms.Group:
    """Build the input and output transforms for PandaOmron.

    Args:
        _model_config: Model configuration supplied by openpi.

    Returns:
        The transforms used for normalization, training, and inference.
    """
    return transforms.Group(inputs=[inputs], outputs=[outputs])
