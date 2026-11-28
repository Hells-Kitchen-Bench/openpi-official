"""Check PandaOmron camera assignments and controller action ordering."""

import numpy as np

from openpi.policies import pandaomron_policy as policy


def test_frame_with_action_chunk():
    """Check one named frame through input and output preprocessing.

    Args:
        None.

    Returns:
        None.
    """
    actions = np.arange(24, dtype=np.float32).reshape(2, 12)
    state = np.arange(16, dtype=np.float32)
    frame = {"observation.state": state, "action": actions, "prompt": "lift the spoon"}
    for value, camera in enumerate(("robot0_agentview_left", "robot0_eye_in_hand", "robot0_agentview_right"), 1):
        frame[f"observation.images.{camera}"] = np.full((3, 8, 9), value / 4, dtype=np.float32)
    packed = policy.inputs(frame)
    for slot, value in zip(("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb"), (64, 128, 191), strict=True):
        np.testing.assert_array_equal(packed["image"][slot], np.full((8, 9, 3), value, dtype=np.uint8))
        assert packed["image_mask"][slot]
    assert packed["prompt"] == frame["prompt"]
    np.testing.assert_array_equal(packed["state"], state)
    np.testing.assert_array_equal(packed["actions"][0], [5, 6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 4])
    padded = np.pad(packed["actions"], ((0, 0), (0, 20)))
    np.testing.assert_array_equal(policy.outputs({"actions": padded})["actions"], actions)
