"""Map PandaOmron LeRobot observations and controller actions to and from π0.5."""

import numpy as np

from openpi import transforms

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
        result["actions"] = action
    return result


def outputs(data: dict) -> dict:
    """Discard model padding and keep the dataset action order.

    Args:
        data: Predictions after action unnormalization.

    Returns:
        A twelve-dimensional action chunk in PandaOmron dataset order.
    """
    return {"actions": np.asarray(data["actions"])[..., :12]}


def transform_group(_model_config) -> transforms.Group:
    """Build the input and output transforms for PandaOmron.

    Args:
        _model_config: Model configuration supplied by openpi.

    Returns:
        The transforms used for normalization, training, and inference.
    """
    return transforms.Group(inputs=[inputs], outputs=[outputs])


def _robocasa_inputs(data: dict) -> dict:
    """Put the end effector before the base as in RoboCasa365 Human300.

    Returns:
        Camera inputs, prompt, reordered state, and optional training actions.
    """
    packed = inputs(data)
    state = packed["state"]
    packed["state"] = np.concatenate((state[7:14], state[:7], state[14:]))
    if "actions" in packed:
        action = packed["actions"]
        packed["actions"] = np.concatenate((action[..., 5:], action[..., :5]), axis=-1)
    return packed


def _robocasa_outputs(data: dict) -> dict:
    """Restore HKB action order after RoboCasa predictions are unnormalized.

    Returns:
        The base, mode, arm, and gripper commands in HKB dataset order.
    """
    action = outputs(data)["actions"]
    return {"actions": np.concatenate((action[..., 7:], action[..., :7]), axis=-1)}


def robocasa_transform_group(model_config) -> transforms.Group:
    """Pack HKB frames using the layout of the RoboCasa365 checkpoint.

    Args:
        model_config: Model configuration supplying the padded vector width.

    Returns:
        Input and output transforms shared by normalization, training, and serving.
    """
    return transforms.Group(
        inputs=[_robocasa_inputs, transforms.PadStatesAndActions(model_config.action_dim)],
        outputs=[_robocasa_outputs],
    )
