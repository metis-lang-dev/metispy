"""A pred's marks (spec 00 §pred, spec 21): `@NAME` or `@NAME(a, b)` after its
namespace. The language gives them no meaning: it carries them to the script's
entry for the pred, beside its declared argument types, and checks only that a
mark's arguments name something declared. metisc does the same (its gate 32;
gate 11's fixture row mark-name-unknown; gate 18's sidecars byte-equal)."""
from pathlib import Path

import pytest

from langpath import LANG
from metis.lang import ast
from metis.lang.compiler import LangError, compile_catalog
from metis.lang.parser import ParseError, parse
from metis.loop.cards import script_of

MARKS = LANG / "corpus" / "marks" / "marks.llp"


def test_marks_are_parsed_in_order_and_printed_back():
    cat = parse(MARKS.read_text())
    preds = {d.name: d for d in cat.decls if isinstance(d, ast.PredDecl)}
    assert preds["pursuing"].marks == (("kept", ()), ("held", ()))
    assert preds["satisfied"].marks == (("ends", ("pursuing",)),)
    assert preds["hint"].marks == (("advice", ()), ("say", ("fair", "wish")))
    assert preds["plain"].marks == ()
    text = ast.pretty(cat)
    assert "pred pursuing(aim,level) : w @kept @held." in text
    assert "pred hint(level) : w @advice @say(fair,wish)." in text
    assert parse(text) == cat                      # the printed form reads back


def test_a_mark_changes_the_unit_not_the_program():
    marked = parse(MARKS.read_text())
    plain = parse(MARKS.read_text().replace(" @kept @held", ""))
    assert ast.pretty(marked) != ast.pretty(plain)   # the unit key moves
    a, b = compile_catalog(marked), compile_catalog(plain)
    assert [e.name for e in a.catalog.entries] == [e.name for e in b.catalog.entries]


def test_the_script_entry_carries_args_and_marks():
    s = script_of({"name": "marks", "text": None, "file": str(MARKS), "relation": "served", "moves": []})
    atoms = {a["name"]: a for a in s["atoms"]}
    assert atoms["pursuing"] == {"name": "pursuing", "doc": "it is open", "args": ["aim", "level"],
                                 "marks": [{"name": "kept", "args": []}, {"name": "held", "args": []}]}
    assert atoms["satisfied"]["marks"] == [{"name": "ends", "args": ["pursuing"]}]
    assert "marks" not in atoms["plain"] and atoms["plain"]["args"] == ["level"]


def test_w_and_first_are_refused_on_a_pred():
    for mark in ("@w 2", "@first"):
        with pytest.raises(ParseError, match="are marks of a rule or a link, not of a pred"):
            parse(MARKS.read_text().replace("@kept @held", mark))


def test_a_mark_repeated_is_refused():
    with pytest.raises(ParseError, match="the mark @kept twice"):
        parse(MARKS.read_text().replace("@kept @held", "@kept @held @kept"))


def test_a_mark_naming_nothing_declared_is_a_finding():
    cat = parse(MARKS.read_text().replace("@ends(pursuing)", "@ends(pursuin)"))
    with pytest.raises(LangError, match="its mark @ends names 'pursuin', which is not declared"):
        compile_catalog(cat)
