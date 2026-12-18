import pytest


@pytest.fixture(autouse=True)
def _private_taste_library(tmp_path, monkeypatch):
    """Every test gets its own empty taste library instead of ~/.local-ai-culling."""
    monkeypatch.setenv("CULLER_TASTE_DIR", str(tmp_path / "taste_library"))
