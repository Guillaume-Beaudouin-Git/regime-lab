"""Locations of the private sibling repository come from the environment, never from the code.

Three scripts read inputs that are not part of this repository. Each location is named by
an environment variable; a script that lacks it stops with a message that says which
variable to set and never prints a path. Everything here runs on temporary files.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from regime_lab import config

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
READERS = ("run_barrier", "apply_m1_realignment", "audit_vehicle_coverage")
LOADED = ("private_propfirm_rules", "private_barrier_simulator")


@pytest.fixture(autouse=True)
def bare_environment(monkeypatch):
    """No test here may depend on the .env of the machine it runs on."""
    for variable in (*config.PRIVATE_LOCATIONS, "SIMULATOR_PATH"):
        monkeypatch.delenv(variable, raising=False)
    yield
    for name in (*LOADED, *(f"{script}_under_test" for script in READERS)):
        sys.modules.pop(name, None)


def load(script: str):
    name = f"{script}_under_test"
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{script}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses look their own module up while it is executed
    spec.loader.exec_module(module)
    return module


def test_an_unset_or_absent_location_is_none(monkeypatch, tmp_path):
    assert config.private_location("REGIME_LAB_PRIVATE_DAILY") is None
    monkeypatch.setenv("REGIME_LAB_PRIVATE_DAILY", "   ")
    assert config.private_location("REGIME_LAB_PRIVATE_DAILY") is None
    monkeypatch.setenv("REGIME_LAB_PRIVATE_DAILY", str(tmp_path / "absent"))
    assert config.private_location("REGIME_LAB_PRIVATE_DAILY") is None


def test_an_existing_location_is_returned(monkeypatch, tmp_path):
    monkeypatch.setenv("REGIME_LAB_PRIVATE_DAILY", str(tmp_path))
    assert config.private_location("REGIME_LAB_PRIVATE_DAILY") == tmp_path
    assert config.require_private_location("REGIME_LAB_PRIVATE_DAILY", "a script") == tmp_path


@pytest.mark.parametrize("variable", sorted(config.PRIVATE_LOCATIONS))
def test_a_missing_variable_says_what_to_set(variable):
    with pytest.raises(SystemExit) as stop:
        config.require_private_location(variable, "scripts/some_script.py")
    message = str(stop.value)
    assert "scripts/some_script.py" in message
    assert f"{variable} is not set" in message
    assert ".env.example" in message
    assert config.PRIVATE_LOCATIONS[variable][1] in message
    assert "SIMULATOR_PATH" not in message


def test_a_wrong_location_is_reported_without_being_printed(monkeypatch, tmp_path):
    wrong = tmp_path / "a-folder-that-is-not-there"
    monkeypatch.setenv("REGIME_LAB_PRIVATE_SIMULATOR", str(wrong))
    with pytest.raises(SystemExit) as stop:
        config.require_private_location("REGIME_LAB_PRIVATE_SIMULATOR", "a script")
    message = str(stop.value)
    assert "is set, but to a location that does not exist" in message
    assert str(wrong) not in message and wrong.name not in message


def test_a_file_where_a_folder_is_expected_is_refused_and_the_reverse(monkeypatch, tmp_path):
    a_file = tmp_path / "a_file.txt"
    a_file.write_text("x", encoding="utf-8")
    for variable, wrong, kind in (("REGIME_LAB_PRIVATE_DAILY", a_file, "folder"),
                                  ("REGIME_LAB_PRIVATE_SIMULATOR", tmp_path, "file")):
        monkeypatch.setenv(variable, str(wrong))
        assert config.private_location(variable) is None
        with pytest.raises(SystemExit) as stop:
            config.require_private_location(variable, "a script")
        assert f"{variable} is set, but not to a {kind}" in str(stop.value)
        assert str(tmp_path) not in str(stop.value)


def test_the_old_variable_is_named_as_no_longer_read(monkeypatch, tmp_path):
    assert config.legacy_hint() == ""
    monkeypatch.setenv("SIMULATOR_PATH", str(tmp_path))
    with pytest.raises(SystemExit) as stop:
        config.require_private_location("REGIME_LAB_PRIVATE_DAILY", "a script")
    message = str(stop.value)
    assert "SIMULATOR_PATH is set: it is no longer read" in message
    assert str(tmp_path) not in message
    assert config.legacy_hint().startswith("SIMULATOR_PATH is set: it is no longer read")


@pytest.mark.parametrize("script", READERS)
def test_the_readers_no_longer_read_the_checkout_variable(script):
    source = (SCRIPTS / f"{script}.py").read_text(encoding="utf-8")
    assert "SIMULATOR_PATH" not in source
    assert "private_location" in source


def test_the_barrier_script_loads_without_the_private_modules_and_then_refuses_to_run():
    barrier = load("run_barrier")
    assert barrier._RULES is None and barrier._SIMULATOR is None
    with pytest.raises(SystemExit) as stop:
        barrier._require_simulator()
    assert "REGIME_LAB_PRIVATE_SIMULATOR is not set" in str(stop.value)


RULES_SOURCE = (
    "FTMO_DAILY_DD_PCT = 0.11\nFTMO_MAX_DD_PCT = 0.22\n"
    "FTMO_MIN_TRADING_DAYS = 3\nFTMO_PROFIT_TARGET_PCT = 0.33\n")
SIMULATOR_SOURCE = (
    "from __future__ import annotations\n"
    "from dataclasses import dataclass\n\n\n"
    "@dataclass\nclass PropfirmConfig:\n    capital: float = 1.0\n\n\n"
    "def make_iter10_trade_generator(*a, **k):\n    return 'generator'\n\n\n"
    "def simulate_n_runs(*a, **k):\n    return 'runs'\n\n\n"
    "def simulate_run(*a, **k):\n    return 'run'\n")


def configure(monkeypatch, tmp_path, *, rules: str = RULES_SOURCE,
              simulator: str = SIMULATOR_SOURCE, suffix: str = ".py"):
    """Two stand-in modules under names that say nothing, and the environment pointing at them."""
    rules_file = tmp_path / f"any_name_for_the_rules{suffix}"
    rules_file.write_text(rules, encoding="utf-8")
    simulator_file = tmp_path / f"any_name_for_the_simulator{suffix}"
    simulator_file.write_text(simulator, encoding="utf-8")
    monkeypatch.setenv("REGIME_LAB_PRIVATE_PROPFIRM_RULES", str(rules_file))
    monkeypatch.setenv("REGIME_LAB_PRIVATE_SIMULATOR", str(simulator_file))


@pytest.mark.parametrize("suffix", [".py", ""])
def test_the_barrier_script_takes_its_modules_from_the_files_the_environment_names(
        monkeypatch, tmp_path, suffix):
    configure(monkeypatch, tmp_path, suffix=suffix)

    barrier = load("run_barrier")

    barrier._require_simulator()
    assert (barrier.FTMO_DAILY_DD_PCT, barrier.FTMO_MAX_DD_PCT) == (0.11, 0.22)
    assert (barrier.FTMO_MIN_TRADING_DAYS, barrier.FTMO_PROFIT_TARGET_PCT) == (3, 0.33)
    assert barrier.PropfirmConfig().capital == 1.0
    assert barrier.simulate_run() == "run" and barrier.simulate_n_runs() == "runs"
    assert barrier.make_iter10_trade_generator() == "generator"


def test_the_barrier_script_refuses_a_folder_where_a_file_is_expected(monkeypatch, tmp_path):
    monkeypatch.setenv("REGIME_LAB_PRIVATE_PROPFIRM_RULES", str(tmp_path))
    monkeypatch.setenv("REGIME_LAB_PRIVATE_SIMULATOR", str(tmp_path))
    barrier = load("run_barrier")
    assert barrier._SIMULATOR is None
    with pytest.raises(SystemExit) as stop:
        barrier._require_simulator()
    assert "REGIME_LAB_PRIVATE_SIMULATOR is set, but not to a file" in str(stop.value)
    assert str(tmp_path) not in str(stop.value)


def test_a_private_file_that_cannot_load_alone_does_not_break_the_import(monkeypatch, tmp_path):
    """Files are loaded one by one, not as a package: importing their own repository fails."""
    configure(monkeypatch, tmp_path, simulator="import a_package_that_is_not_there\n")

    barrier = load("run_barrier")  # must not raise

    assert barrier._SIMULATOR is None
    assert "private_barrier_simulator" not in sys.modules
    with pytest.raises(SystemExit) as stop:
        barrier._require_simulator()
    message = str(stop.value)
    assert "REGIME_LAB_PRIVATE_SIMULATOR" in message
    assert "could not be loaded on its own (ModuleNotFoundError)" in message
    assert str(tmp_path) not in message


def test_a_file_that_is_not_the_expected_module_is_named_by_what_it_lacks(monkeypatch, tmp_path):
    configure(monkeypatch, tmp_path, rules="FTMO_DAILY_DD_PCT = 0.11\n")

    barrier = load("run_barrier")  # must not raise

    assert barrier._RULES is None
    with pytest.raises(SystemExit) as stop:
        barrier._require_simulator()
    message = str(stop.value)
    assert "REGIME_LAB_PRIVATE_PROPFIRM_RULES" in message
    assert "does not define FTMO_MAX_DD_PCT" in message
    assert str(tmp_path) not in message


def test_the_two_futures_readers_take_their_folder_from_the_environment(monkeypatch, tmp_path):
    realignment = load("apply_m1_realignment")
    coverage = load("audit_vehicle_coverage")
    assert realignment.futures_dir() is None  # this one runs without it and skips a check
    with pytest.raises(SystemExit) as stop:
        coverage.futures_dir()
    assert "REGIME_LAB_PRIVATE_DAILY is not set" in str(stop.value)

    monkeypatch.setenv("REGIME_LAB_PRIVATE_DAILY", str(tmp_path))
    assert realignment.futures_dir() == tmp_path
    assert coverage.futures_dir() == tmp_path
