"""Optional Colab helpers for persisting model checkpoints to Google Drive."""

from __future__ import annotations

import shutil
from pathlib import Path


def mount_drive(mount_path: str = "/content/drive") -> None:
    from google.colab import drive

    drive.mount(mount_path)


def copy_directory(source, destination) -> None:
    """Copy every file under `source` into `destination`, creating it if needed."""
    source, destination = Path(source), Path(destination)
    if not source.exists():
        raise FileNotFoundError(f"Source directory not found: {source}")
    destination.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, destination, dirs_exist_ok=True)
    print(f"Copied {source} -> {destination}")
