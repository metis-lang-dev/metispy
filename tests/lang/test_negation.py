"""`~p` in a premise (metis-lang spec/00 §5b): p one of a declared pair (a
two-member family, or an invariant summing to 1, neither member taking
arguments) is read as `$q`, its partner. Sugar at the source: the program,
its wire and its key are those of the same rules written `$q` by hand, in
metispy as in metisc (ci gate 34 holds metisc to it, gate 12 the two
toolchains' wires). Every other `~` is refused, with metisc's words."""

import os
import re
import subprocess

import pytest

from langpath import LANG
from metis.kernel.artifact import metisc
from metis.lang import ast, parser
from metis.lang.compiler import LangError, load_llp

NEG = LANG / "corpus/negation"


def _wire(program):
    from metis.kernel.artifact import served_doc
    from metis.kernel.wire import emit_artifact
    doc, case, _ = served_doc(program, [])
    return emit_artifact(doc, doc.catalog.ground(dict(case["init"])), case["steps"])


def _program(doc):
    """What a compiled catalog is, without its name: its rules, links and Horn world."""
    c = doc.catalog
    return (sorted(map(repr, c.entries)), repr(c.sig), repr(c.bwd),
            repr(doc.families), repr(doc.invariants))


def test_the_parser_reads_a_negation_and_the_printer_keeps_it():
    cat = parser.parse_file(NEG / "sugar.llp")
    (stage,) = [d for d in cat.decls if isinstance(d, ast.Stage)]
    light = next(r for r in stage.rules if r.name == "light")
    assert light.body[0] == ast.Not(ast.Atom("lit"))
    assert "light [dyn] : ~lit * want_light -o lamp_on." in ast.pretty(cat)
    assert parser.parse(ast.pretty(cat)) == cat


def test_resolving_rewrites_it_to_the_partners_read():
    from metis.lang.compiler import resolve_includes
    cat = resolve_includes(parser.parse_file(NEG / "sugar.llp"), NEG)
    body = {r.name: r.body for d in cat.decls if isinstance(d, ast.Stage) for r in d.rules}
    assert body["light"][0] == ast.Atom("dark", persist=True)          # a family's other member
    assert body["wait"][0] == ast.Atom("tools_held", persist=True)     # an invariant's
    assert body["rerun"][0] == ast.Atom("tools_free", persist=True)
    assert not any(isinstance(e, ast.Not) for b in body.values() for e in b)


def test_sugar_and_hand_are_one_program_and_one_wire():
    s, h = load_llp(NEG / "sugar.llp"), load_llp(NEG / "hand.llp")
    assert _program(s) == _program(h)
    assert _wire(NEG / "sugar.llp") == _wire(NEG / "hand.llp")


def test_a_packs_negation_reads_its_bases_pairs():
    base = load_llp(NEG / "base.llp")
    p, ph = load_llp(NEG / "pack.llp", base=base), load_llp(NEG / "pack_hand.llp", base=base)
    assert _program(p) == _program(ph)


def test_control_the_member_itself_is_another_program(tmp_path):
    (tmp_path / "pairs.llp").write_text((NEG / "pairs.llp").read_text())
    (tmp_path / "c.llp").write_text((NEG / "sugar.llp").read_text().replace("~lit", "$lit"))
    assert _wire(tmp_path / "c.llp") != _wire(NEG / "sugar.llp")


@pytest.mark.skipif(metisc() is None, reason="no metisc ($METISC, or on PATH)")
def test_metispys_wire_is_metiscs():
    out = subprocess.run([metisc(), "--wire", "sugar.llp"], cwd=NEG, check=True,
                         capture_output=True, text=True).stdout
    assert _wire(NEG / "sugar.llp") == out


def test_every_non_pair_is_refused_with_metiscs_words():
    gold = (LANG / "corpus/goldens/negation_refusals.txt").read_text().splitlines()
    want = [re.sub(r"^refusals\.llp:(\d+): ", r"line \1: ", g) for g in gold if g.startswith("refusals.llp:")]
    with pytest.raises(LangError) as e:
        load_llp(NEG / "refusals.llp")
    got = [m.strip() for m in str(e.value).splitlines() if m.strip().startswith("line ")]
    assert got == want and len(want) == 6


@pytest.mark.parametrize("name", ["parse_dollar.llp", "parse_type.llp", "parse_head.llp"])
def test_the_parser_refuses_a_negated_read_a_negated_type_and_a_negated_head(name):
    gold = [g for g in (LANG / "corpus/goldens/negation_refusals.txt").read_text().splitlines()
            if g.startswith("parse error: ")]
    words = dict(zip(["parse_dollar.llp", "parse_type.llp", "parse_head.llp"], gold))[name].split(": ", 2)[2]
    with pytest.raises(Exception) as e:
        parser.parse_file(NEG / name)
    assert words in str(e.value)


# -- a pair over types (spec/00 §5a): one member per tuple, ~p(X, Y) is $q(X, Y) ------------------------------

def test_a_pair_over_types_parses_prints_and_keeps_its_types():
    cat = parser.parse_file(NEG / "tuples.llp")
    fam = next(d for d in cat.decls if isinstance(d, ast.FamilyDecl))
    inv = next(d for d in cat.decls if isinstance(d, ast.InvariantDecl))
    assert (fam.name, fam.over, fam.members) == ("going", ("job", "place"), ("going_on", "still"))
    assert ast.decl_line(inv) == "invariant seat(place) (seat_free seat_taken) : 1."
    assert parser.parse(ast.pretty(cat)) == cat
    assert load_llp(NEG / "tuples.llp").over == {"family/going": ("job", "place"), "invariant/seat": ("place",)}


def test_a_typed_negation_passes_its_arguments_through():
    from metis.lang.compiler import resolve_includes
    cat = resolve_includes(parser.parse_file(NEG / "tuples.llp"), NEG)
    body = {r.name: r.body for d in cat.decls if isinstance(d, ast.Stage) for r in d.rules}
    assert str(body["ask"][0]) == "$still(J,here)" and str(body["sweep"][0]) == "$going_on(J,S)"
    assert str(body["note"][0]) == "$seat_taken(S)"


def test_typed_sugar_and_hand_are_one_program_and_one_wire():
    assert _program(load_llp(NEG / "tuples.llp")) == _program(load_llp(NEG / "tuples_hand.llp"))
    assert _wire(NEG / "tuples.llp") == _wire(NEG / "tuples_hand.llp")


@pytest.mark.skipif(metisc() is None, reason="no metisc ($METISC, or on PATH)")
def test_metispys_typed_wire_is_metiscs():
    out = subprocess.run([metisc(), "--wire", "tuples.llp"], cwd=NEG, check=True,
                         capture_output=True, text=True).stdout
    assert _wire(NEG / "tuples.llp") == out


def test_a_pair_over_types_is_refused_with_metiscs_words():
    """Members over other types (an arity, a type, an invariant's), a sum moved at one tuple, ~ with another number
    of arguments. metispy prefixes a rule's finding with its line, metisc every finding with file:line."""
    gold = [re.sub(r"^tuples_refused\.llp:\d+: ", "", g)
            for g in (LANG / "corpus/goldens/negation_refusals.txt").read_text().splitlines()
            if g.startswith("tuples_refused.llp:")]
    with pytest.raises(LangError) as e:
        load_llp(NEG / "tuples_refused.llp")
    got = [re.sub(r"^line \d+: ", "", m.strip()) for m in str(e.value).splitlines()[1:]]
    assert got == gold and len(gold) == 6


def test_an_invariant_over_types_holds_its_sum_at_each_tuple_that_holds_a_member():
    """here holds 2 (refused), porch 1 (beyond the type's members: fine), hall none (no row: none ever)."""
    from metis.lint import init_counts, invariant_init
    doc = load_llp(NEG / "tuples_init.llp")
    d = invariant_init(doc, init_counts((NEG / "tuples_init.llp").read_text()))
    assert [(x.code, dict(x.data).get("tuple"), dict(x.data)["held"]) for x in d] == [("invariant-init", "here", "2")]
    gold = (LANG / "corpus/goldens/negation_refusals.txt").read_text()
    assert d[0].hint in gold
    # CONTROL: the same invariant over no types sums every tuple: 3 tokens, refused once overall
    doc.over = {}
    d = invariant_init(doc, init_counts((NEG / "tuples_init.llp").read_text()))
    assert [(dict(x.data).get("tuple"), dict(x.data)["held"]) for x in d] == [(None, "3")]
