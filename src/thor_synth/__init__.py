"""THOR Vietnam synthetic-data pipeline."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("thor-vietnam-synth")  # single source: pyproject.toml
except PackageNotFoundError:  # running from a source tree without installing it
    __version__ = "0.0.0+unknown"
