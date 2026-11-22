"""Data-root resolution (large artifacts live outside Git)."""
import os
from pathlib import Path


def data_root() -> Path:
    return Path(os.environ.get("MLIP_DATA", "~/mlip-data")).expanduser()


def data_path(*parts) -> Path:
    return data_root().joinpath(*parts)
