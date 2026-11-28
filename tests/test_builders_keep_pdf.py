"""The document builders must not overwrite the PDFs handed in on 2026-09-25.

Since 2026-11-28 the HTML pages no longer show any level of a private strategy, and the
PDFs are kept as they were handed in (docs/ERRATA.md). A builder run without --pdf writes
the HTML page and stops there.
"""

import importlib
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
BUILDERS = {
    "build_presentation": "presentation_regimes",
    "build_presentation_partie2": "presentation_partie2",
    "build_dossier": "dossier_regimes",
}


@pytest.mark.parametrize("name, stem", sorted(BUILDERS.items()))
def test_builder_writes_the_page_and_leaves_the_pdf(name, stem, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    module = importlib.import_module(name)

    def refuse(*args, **kwargs):
        raise AssertionError("the builder tried to print a PDF")

    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(module, "OUT_DIR", tmp_path)
    monkeypatch.setattr(module, "build_html", lambda: "<html></html>")
    monkeypatch.setattr(subprocess, "run", refuse)
    monkeypatch.setattr(sys, "argv", [name])

    module.main()

    assert (tmp_path / f"{stem}.html").read_text(encoding="utf-8") == "<html></html>"
    assert not (tmp_path / f"{stem}.pdf").exists()


@pytest.mark.parametrize("name", sorted(BUILDERS))
def test_builder_holds_no_level_of_the_private_sleeve(name):
    """The crypto trend sleeve is private: its Sharpe ratios are not in the source."""
    source = (SCRIPTS / f"{name}.py").read_text(encoding="utf-8")
    for level in ('"1,13"', "1.13, 12.3", "3,89", "3.89", "CRYPTO_ROWS"):
        assert level not in source, f"{name}.py still holds {level}"
