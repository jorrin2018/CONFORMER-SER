"""Fixtures comunes a todos los tests."""
import pytest


@pytest.fixture(autouse=True)
def _sin_ajustes_de_gpu_locales(monkeypatch):
    """La seccion gpu de config/local_paths.yaml (batch fisico, TF32) es de cada maquina:
    los tests ven los valores de los YAML, corran donde corran."""
    from src.utils import local_paths
    monkeypatch.setattr(local_paths, "_gpu_cache", {})
