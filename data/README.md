# Data Directory

TacRoller demonstrations are stored as episode-centric Zarr groups. A typical dataset is organized as:

```
TacRollerDataset.zarr/
├── metadata.json            # Sensor calibration, normalization stats
├── episodes/
│   ├── 000000/
│   │   ├── observations/
│   │   │   ├── rgb_tactile  # (T, 3, H, W) uint8 tactile RGB frames
│   │   │   ├── force_torque # (T, 6) float32 wrench readings
│   │   │   ├── camera_pose  # (T, 7) float32 xyz + quaternion
│   │   │   ├── end_effector_pose # (T, 7) float32 xyz + quaternion
│   │   │   ├── joint_position    # (T, Nq) float32 joint angles
│   │   │   └── joint_velocity    # (T, Nq) float32 joint speeds
│   │   ├── actions          # (T, action_dim) float32 teleop commands
│   │   └── timestamps       # (T,) float64 monotonic clock
│   └── ...
└── version.txt              # Schema versioning for loaders
```

Use `scripts/collect_tacroller.py` to inspect the expected layout. Raw sensor dumps can be staged in a temporary folder before being written to Zarr for long-term storage.
