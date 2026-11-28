"""Registra el marcador `stress` y silencia el log solo mientras corren estas pruebas (generan miles de líneas)."""
import logging
import warnings

import pytest


def pytest_configure(config):
    config.addinivalue_line("markers", "stress: pruebas de estrés y límites (más lentas que las unitarias)")


@pytest.fixture(autouse=True)
def quiet_logs():
    logging.disable(logging.CRITICAL)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        yield
    logging.disable(logging.NOTSET)
