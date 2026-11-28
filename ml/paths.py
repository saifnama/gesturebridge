"""Paths shared by the offline model tools."""

from pathlib import Path

WEB_ASSETS = Path(__file__).resolve().parents[1] / "web" / "public"
WEB_MODELS = WEB_ASSETS / "models"
