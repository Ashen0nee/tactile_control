"""Placeholder CLI for collecting TacRoller demonstrations.

The command line interface documents the modalities that will be
recorded into the Zarr dataset.  A future implementation will stream
ROS or hardware driver messages, align them by timestamp, and write
into the layout defined in :mod:`tactile_control.data.layouts`.
"""
from __future__ import annotations

import sys
from dataclasses import asdict
from pathlib import Path
from pprint import pprint

# Ensure the tactile_control package is importable when running from the repository root.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tactile_control.data.layouts import default_tacroller_spec


def main() -> None:
    """Print the TacRoller dataset specification."""

    spec = default_tacroller_spec()
    print("TacRoller Zarr Episode Layout\n===============================")
    print("Observations:")
    for key, array in spec.observations.items():
        print(f"- {key}: {array.name}")
        pprint(asdict(array))
    print("\nActions:")
    pprint(asdict(spec.actions) if spec.actions else None)
    print("\nTimestamps:")
    pprint(asdict(spec.timestamps) if spec.timestamps else None)
    print("\nMetadata keys:")
    for item in spec.metadata_keys:
        print(f"- {item}")


if __name__ == "__main__":
    main()
