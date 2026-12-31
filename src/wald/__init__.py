"""Wald — enterprise information hub for AI agents and humans."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("wald")
except PackageNotFoundError:  # pragma: no cover - editable/uninstalled fallback
    __version__ = "0.2.0"
