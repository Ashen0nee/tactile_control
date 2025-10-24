"""Dataset layout definitions for TacRoller Zarr stores.

This module documents the structure of the TacRoller demonstrations.
It mirrors the reactive diffusion policy episode-centric layout while
capturing the additional tactile and force/torque modalities.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Sequence


@dataclass(frozen=True)
class ArraySpec:
    """Specification for a single Zarr array."""

    name: str
    shape: Sequence[int]
    dtype: str
    description: str


@dataclass(frozen=True)
class TacRollerEpisodeSpec:
    """Organizes the arrays stored for each TacRoller episode."""

    observations: Dict[str, ArraySpec] = field(default_factory=dict)
    actions: ArraySpec | None = None
    timestamps: ArraySpec | None = None
    metadata_keys: List[str] = field(default_factory=list)


def default_tacroller_spec() -> TacRollerEpisodeSpec:
    """Return the default TacRoller Zarr layout.

    The layout follows the recommendation of storing tactile RGB frames,
    six-axis force/torque readings, camera extrinsics, end-effector poses,
    and robot joint states per episode.  The metadata keys provide hooks
    for normalization statistics and calibration parameters.
    """

    observations = {
        "rgb_tactile": ArraySpec(
            name="observations/rgb_tactile",
            shape=("T", 3, "H", "W"),
            dtype="uint8",
            description=(
                "HBV-ZERO-V3.0 tactile RGB frames captured from the TacRoller sensor. "
                "Images are stored in CHW layout with per-pixel uint8 values."
            ),
        ),
        "force_torque": ArraySpec(
            name="observations/force_torque",
            shape=("T", 6),
            dtype="float32",
            description="Six-axis force (Fx,Fy,Fz) and torque (Tx,Ty,Tz) from the TacRoller sensor.",
        ),
        "camera_pose": ArraySpec(
            name="observations/camera_pose",
            shape=("T", 7),
            dtype="float32",
            description=(
                "HBV-ZERO-V3.0 camera pose as position xyz plus quaternion wxyz aligned to the base frame."
            ),
        ),
        "end_effector_pose": ArraySpec(
            name="observations/end_effector_pose",
            shape=("T", 7),
            dtype="float32",
            description=(
                "Robot end-effector pose encoded as position xyz plus quaternion wxyz in the world frame."
            ),
        ),
        "joint_position": ArraySpec(
            name="observations/joint_position",
            shape=("T", "Nq"),
            dtype="float32",
            description="Robot joint positions for all controllable joints in radians.",
        ),
        "joint_velocity": ArraySpec(
            name="observations/joint_velocity",
            shape=("T", "Nq"),
            dtype="float32",
            description="Robot joint velocities in radians per second.",
        ),
    }

    actions = ArraySpec(
        name="actions",
        shape=("T", "action_dim"),
        dtype="float32",
        description="Per-timestep control command (e.g., delta end-effector twist) emitted by teleoperation.",
    )

    timestamps = ArraySpec(
        name="timestamps",
        shape=("T",),
        dtype="float64",
        description="Monotonic timestamps (seconds) aligned across modalities for interpolation.",
    )

    metadata_keys = [
        "normalization/force_torque",
        "normalization/end_effector_pose",
        "normalization/joint_state",
        "calibration/camera_extrinsics",
        "calibration/force_bias",
    ]

    return TacRollerEpisodeSpec(
        observations=observations,
        actions=actions,
        timestamps=timestamps,
        metadata_keys=metadata_keys,
    )


__all__ = ["ArraySpec", "TacRollerEpisodeSpec", "default_tacroller_spec"]
