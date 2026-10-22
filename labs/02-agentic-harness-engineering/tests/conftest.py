"""Load exercise functions without starting an API client or live agent."""
import importlib.util
import sys
from pathlib import Path
import pytest

LAB = Path(__file__).resolve().parents[1]


def pytest_addoption(parser):
    # Lab 1 also defines this flag; allow both suites to be collected together.
    try:
        parser.addoption("--solution", action="store_true", help="Use local instructor implementation")
    except ValueError:
        pass


@pytest.fixture(scope="session")
def support():
    spec = importlib.util.spec_from_file_location("lab2_support", LAB / "lab_support.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def exercises(request, support):
    name = "agent_solved.py" if request.config.getoption("--solution") else "agent.py"
    path = LAB / name
    if not path.exists():
        pytest.fail(f"Exercise file not found: {path}")
    spec = importlib.util.spec_from_file_location("lab2_exercises", path)
    module = importlib.util.module_from_spec(spec)
    previous = sys.modules.get("lab_support")
    sys.modules["lab_support"] = support
    try:
        spec.loader.exec_module(module)
    finally:
        if previous is None:
            sys.modules.pop("lab_support", None)
        else:
            sys.modules["lab_support"] = previous
    return vars(module)
