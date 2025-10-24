# Tactile Control

`Tactile Control` is an experimental repository for developing diffusion-based policies for robotic manipulation with TacRoller-based tactile sensing. The project structure is inspired by [reactive_diffusion_policy](https://github.com/xiaoxiaoxh/reactive_diffusion_policy) and [diffusion_policy](https://github.com/real-stanford/diffusion_policy), but the data pipeline is adapted to TacRoller's multi-modal force, torque, and tactile imagery streams stored in Zarr.

## Repository Layout

```
.
├── configs/              # Configuration files for training and evaluation experiments
├── data/                 # Zarr-backed TacRoller datasets and normalization statistics
├── docs/                 # High-level project documentation
├── experiments/          # Experiment tracking artifacts and analysis scripts
├── notebooks/            # Exploratory research notebooks
├── scripts/              # Entry-point scripts for data collection, training, and rollout
├── tactile_control/      # Python package containing policy, model, and dataset modules
│   ├── data/             # Data layout specifications and collection helpers
│   ├── datasets/
│   ├── models/
│   ├── policies/
│   ├── training/
│   └── utils/
└── tests/                # Automated tests and validation suites
```

## TacRoller Data Modalities

TacRoller replaces a conventional gripper with a tactile roller that integrates:

- A six-axis force/torque sensor for contact wrench estimation.
- An HBV-ZERO-V3.0 HD camera capturing high-resolution tactile RGB images.
- A deformable silicone surface that imprints object geometry.

Demonstrations are stored per episode in a Zarr hierarchy. Each episode tracks:

- `observations/rgb_tactile`: CHW tactile RGB frames.
- `observations/force_torque`: Calibrated force and torque vectors.
- `observations/camera_pose`: Camera pose (xyz + quaternion) for each frame.
- `observations/end_effector_pose`: End-effector pose aligned to the world frame.
- `observations/joint_position` and `observations/joint_velocity`: Robot proprioception for redundancy and diagnostics.
- `actions`: Control commands (e.g., delta twists or joint velocities).
- `timestamps`: Monotonic timestamps shared across modalities.

Normalization statistics (e.g., force bias, joint limits) and calibration data (camera extrinsics, force zero offsets) live under episode metadata to simplify dataset loading.

## Getting Started

This repository is a scaffold. Populate the directories with code, configuration files, and datasets as development proceeds. The `scripts/collect_tacroller.py` entry point demonstrates the expected dataset layout and will evolve into the actual data collection CLI.
