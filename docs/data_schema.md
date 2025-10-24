# TacRoller Zarr Schema

This document summarizes the TacRoller dataset specification implemented in `tactile_control.data.layouts`.

## Episode Group

Each demonstration is saved under `episodes/{episode_id}`. Inside each episode we store:

| Array | Shape | Dtype | Description |
|-------|-------|-------|-------------|
| `observations/rgb_tactile` | `(T, 3, H, W)` | `uint8` | HBV-ZERO-V3.0 tactile RGB frames in CHW layout. |
| `observations/force_torque` | `(T, 6)` | `float32` | Six-axis force and torque (Fx,Fy,Fz,Tx,Ty,Tz) from TacRoller. |
| `observations/camera_pose` | `(T, 7)` | `float32` | Camera translation xyz and quaternion wxyz relative to the world. |
| `observations/end_effector_pose` | `(T, 7)` | `float32` | End-effector translation xyz and quaternion wxyz. |
| `observations/joint_position` | `(T, Nq)` | `float32` | Joint angles in radians for all controllable joints. |
| `observations/joint_velocity` | `(T, Nq)` | `float32` | Joint angular velocities in radians per second. |
| `actions` | `(T, action_dim)` | `float32` | Teleoperation control command per timestep. |
| `timestamps` | `(T,)` | `float64` | Monotonic timestamps (seconds). |

## Metadata

Episode attributes contain:

- `normalization/force_torque`: mean and std for wrench normalization.
- `normalization/end_effector_pose`: mean and std for pose features.
- `normalization/joint_state`: mean and std for joint position/velocity.
- `calibration/camera_extrinsics`: 4x4 transformation matrix serialized as a flat list.
- `calibration/force_bias`: Force/torque zero offset vector applied during preprocessing.

A top-level `metadata.json` file stores dataset-wide notes such as sensor serial numbers, calibration dates, and the schema version string present in `version.txt`.

## Rationale

- **Zarr** allows chunked writes so tactile frames, force readings, and joint states collected at different frequencies can be stored without resampling during capture.
- **Joint states** provide redundancy. Even though end-effector pose is recorded, joint angles and velocities help diagnose controller issues and improve policy conditioning.
- **Timestamps** remain the ground-truth alignment primitive. Downstream loaders can resample or interpolate to the model horizon as needed.
