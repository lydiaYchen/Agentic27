import importlib.util
from pathlib import Path

import pytest


def pytest_addoption(parser):
    parser.addoption(
        "--solution", action="store_true",
        help="Test lab_support_solved.py instead of the student helper.",
    )


@pytest.fixture(scope="session")
def support(request):
    name = "lab_support_solved" if request.config.getoption("--solution") else "lab_support"
    path = Path(__file__).resolve().parents[1] / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
