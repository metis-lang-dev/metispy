"""Include once (metis-lang spec/00 §4, 2026-12-01): a unit met again is spliced once where nothing is hidden on either
way to it; this toolchain against metis-lang's corpus/once and metisc. The rules are counted: one lost with no error is
what a careless include-once does (a rule hidden on the first way, then the plain include skipped)."""

import os
import subprocess
from collections import Counter

import pytest

from langpath import LANG
from metis.kernel.artifact import metisc
from metis.kernel.diagnostics import render_text
from metis.lang import ast, parse_file, resolve_includes
from metis.lang.compiler import LangError, diagnose

ONCE = LANG / "corpus/once"
DUP = LANG / "corpus/dup"
pytestmark = pytest.mark.skipif(not (ONCE / "once_diamond.llp").is_file(), reason="no corpus/once beside")
REFUSED = {"hide_first": "hiding-shadow", "hide_second": "hiding-shadow", "hide_unit": "hiding-shadow",
           "copied": "rule-duplicate", "cycle": "include-cycle"}


@pytest.fixture(autouse=True)
def _here():
    here = os.getcwd()
    os.chdir(ONCE)
    yield
    os.chdir(here)


def _rules(path):
    cat = resolve_includes(parse_file(path), path.parent)
    return Counter(r.name for s in cat.decls if isinstance(s, ast.Stage) for r in s.rules)


def _metisc(*args):
    mc = metisc()
    if not mc:
        pytest.skip("no metisc: the python half only")
    r = subprocess.run([mc, *args], capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=60)
    return r.stdout + r.stderr


@pytest.mark.parametrize("name", ["diamond", "twice", "dirs"])
def test_every_rule_is_there_once_as_in_the_hand_copy(name):
    copy = _rules(ONCE / "once_copy.llp")
    assert copy == Counter(["warn", "clean", "tell", "finish"])
    assert _rules(ONCE / f"once_{name}.llp") == copy
    assert diagnose(f"once_{name}.llp") == []


def test_two_files_whose_paths_fold_to_one_text_are_both_there():
    assert (ONCE / "lk").is_symlink()
    assert _rules(ONCE / "once_link.llp") == Counter(["say_here", "say_there"])


def test_corpus_dups_diamond_is_spliced_once():
    assert set(_rules(DUP / "dup_diamond.llp").values()) == {1}


@pytest.mark.parametrize("name", sorted(REFUSED))
def test_refused_in_metiscs_words(name):
    ds = diagnose(f"once_{name}.llp")
    assert [d.code for d in ds] == [REFUSED[name]]
    with pytest.raises(LangError):
        resolve_includes(parse_file(ONCE / f"once_{name}.llp"), ONCE)
    assert "".join(render_text(d) for d in ds) == _metisc("--diagnostics", f"once_{name}.llp")


def test_layers_and_stages_are_adopted_though_the_unit_is_spliced_once():
    cat = resolve_includes(parse_file(ONCE / "once_diamond.llp"), ONCE)
    assert tuple(cat.layers) == ("dyn",) and tuple(cat.stages) == ("act",)


def test_each_program_starts_afresh():
    """What one program spliced is not skipped in the next."""
    assert _rules(ONCE / "once_diamond.llp") == _rules(ONCE / "once_diamond.llp")
