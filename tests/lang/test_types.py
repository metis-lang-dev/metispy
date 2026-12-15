"""Subtypes, open types, interfaces (metis-lang spec 21): the same text,
findings and ground wires as metisc's, over the corpus its gate 31 runs."""

import os
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from metis.kernel.artifact import served_doc
from metis.kernel.wire import emit_artifact
from metis.lang import ast
from metis.lang.compiler import diagnose, load_llp
from metis.lang.parser import parse, parse_file

LANG = Path(__file__).resolve().parents[3] / "metis-lang"
TYPES = LANG / "corpus/types"
DESK = TYPES / "concern"
METISC = Path(os.environ.get("METISC") or LANG / "src/metisc")
HOME = dict(room=["study", "hall"], device=["fan1"], light=["lamp2", "lamp1"],
            dimmer=["dim1", "dim2"], heater=["stove"])
ACTS = dict(act=[], switching=["lamp_on"], unlocking=["front_door"],
            booking=["dentist", "flight"])

pytestmark = pytest.mark.skipif(not TYPES.exists(),
                                reason="metis-lang beside this checkout")


@pytest.mark.parametrize("f", sorted(TYPES.rglob("*.llp")),
                         ids=lambda f: f"{f.parent.name}/{f.stem}")
def test_round_trip(f):
    a = parse_file(f)
    assert parse(ast.pretty(a)) == a


@pytest.mark.parametrize("program, extensions, members", [
    (TYPES / "home.llp", [], HOME),
    (TYPES / "declared.llp", [], None),      # no variable over an open type
    (TYPES / "case.llp", [], None),          # its own `#member`s
    (TYPES / "tie.llp", [], dict(dev=["zed", "bea"], lamp=["abe"])),
    (TYPES / "kinds.llp", [], {"ours": ["v1", "v2"], "thing": ["t1"],
                               "class": ["c1"]}),    # one member, twice in a head
    (DESK / "desk.llp", [DESK / "home.llp", DESK / "bookings.llp"], ACTS),
], ids=["home", "declared", "case", "tie", "kinds", "desk"])
def test_ground_wire_is_metiscs(program, extensions, members):
    if not METISC.exists():
        pytest.skip("no metisc")
    cmd = [str(METISC), "--wire", str(program)]
    for e in extensions:
        cmd += ["--extension", str(e)]
    for t, ms in (members or {}).items():
        cmd += ["--members", f"{t}={','.join(ms)}"]
    want = subprocess.run(cmd, capture_output=True, text=True, check=True)
    doc, case, _ = served_doc(program, extensions)
    cat = doc.catalog.with_members(members) if members else doc.catalog
    got = emit_artifact(replace(doc, catalog=cat),
                        cat.ground(dict(case["init"])), case["steps"])
    assert got == want.stdout


@pytest.mark.parametrize("f", sorted((TYPES / "refused").glob("*.llp")),
                         ids=lambda f: f.stem)
def test_refused_as_written(f):
    want = f.read_text().splitlines()[0].removeprefix("% refused: ")
    assert any(want in d.text for d in diagnose(f))


def test_one_verb_over_a_base_of_two_kinds_is_one_row_for_each():
    """corpus/types/devices.llp: `on` over ha_device is one `does` for a lamp
    and one for a dehumidifier; ha_device, with no class, is a base."""
    assert not [d.text for d in diagnose(TYPES / "devices.llp")
                if d.code.startswith("interface")]


def test_an_agent_that_says_nothing_of_its_acts_is_refused():
    f = DESK / "forgot.llp"
    want = f.read_text().splitlines()[0].removeprefix("% refused: ")
    assert any(want in d.text for d in diagnose(f, base=DESK / "desk.llp"))


@pytest.mark.parametrize("members, why", [
    (dict(nowhere=["x"]), "no such type"),
    (dict(room=["hall", "hall"]), "stated twice"),
])
def test_members_refused(members, why):
    with pytest.raises(ValueError, match=why):
        load_llp(TYPES / "home.llp").catalog.with_members(members)


@pytest.mark.parametrize("atom, why", [
    ("in_room(X,Y)", "one variable"), ("swapped(X,X)", "one variable"),
    ("nope(X)", "no predicate"), ("idle(X,Y)", "one variable"),
    ("idle(X,hall)", "as it is declared")])
def test_a_start_over_a_type_is_one_variable_of_a_predicate(atom, why):
    with pytest.raises(ValueError, match=why):
        load_llp(TYPES / "home.llp").catalog.start({atom: 1})


def test_an_atom_named_outright_keeps_its_count():
    cat = load_llp(TYPES / "home.llp").catalog.with_members(HOME)
    got = cat.start({"idle(X)": 1, "idle(fan1)": 0})
    assert "idle(fan1)" not in got and got["idle(lamp1)"] == 1 \
        and got["idle(boiler)"] == 1


def test_members_arrive_in_the_shell(tmp_path):
    from metis.lang.repl import Repl
    (tmp_path / "t.llp").write_text("""catalog t 1.
layers (dyn).
stages (go).
type device open.
type light < device open.
namespace n produce (dyn).
pred off(device) : n.
pred on(device) : n.
pred spare(device) : n.
stage go {
  %% A light goes on.
  put_on [dyn] : off(L) * L : light -o on(L).
}
#init spare(D) 1
""")
    s = Repl(str(tmp_path / "t.llp"))
    said = []
    s._say = said.append
    rules = lambda: [str(ev.name) for _, _, ev in s.events_tbl]
    assert rules() == []
    s.do_member("light lamp")
    s.do_member("device fan")
    assert len(rules()) == 1 and "lamp" in rules()[0]
    assert s.counts == {"spare(lamp)": 1, "spare(fan)": 1}
    s.counts = {"off(lamp)": 1, "spare(fan)": 1}
    s.do_member("light ~lamp")
    assert "the state holds off(lamp)" in said[-1] and len(rules()) == 1
    s.do_reload("")                       # what arrived outlives a reload
    assert len(rules()) == 1
    assert s.counts == {"off(lamp)": 1, "spare(fan)": 1}
    s.counts = {"spare(lamp)": 1, "spare(fan)": 1}
    s.do_member("light ~lamp")
    assert rules() == [] and s.counts == {"spare(fan)": 1}
    s.do_member("device fan")
    assert "stated twice" in said[-1]


def test_a_case_says_who_is_there(tmp_path):
    from metis.lang.directives import embedded_case, peopled, render_run
    from metis.lang.repl import Repl
    f = TYPES / "case.llp"
    case = embedded_case(f.read_text())
    doc = peopled(load_llp(f), case)
    got = render_run("case", case, doc.catalog.ground(case["init"]))
    if METISC.exists():
        want = subprocess.run([str(METISC), "--run", str(f)], text=True,
                              capture_output=True, check=True).stdout
        assert got.replace(" exact=1", "").strip() == want.strip()
    s = Repl(str(f))
    assert s.counts == {"free(k1)": 1, "counting(k2)": 1, "due(k2)": 1,
                        "cmd_timer": 1}
    s._say = lambda *_: None
    s.do_member("timer k3")                   # one more than the case has
    assert s.counts["free(k3)"] == 1
    s.counts.pop("free(k1)")
    saved = tmp_path / "saved.llp"
    s.do_save(str(saved))
    again = Repl(str(saved))
    assert again.counts == s.counts
    again._say = lambda *_: None
    again.do_member("timer k4")
    assert again.counts["free(k4)"] == 1


def test_a_program_carried_as_its_rules_has_the_key_the_link_gave_it(tmp_path, monkeypatch):
    """The load check of an image (metis.catalog.image.key_mismatches) for a package that says carried: rules: its key
    is of its rules, and a rule changed since the link is found."""
    import json
    from metis.catalog.image import program_key
    from metis.catalog.manifests import Domain
    if not METISC.exists():
        pytest.skip("no metisc")
    monkeypatch.setenv("METISC", str(METISC))
    pkg = tmp_path / "beds"
    pkg.mkdir()
    src = ('catalog beds 1.\nprovenance text "t" "2026-12-15".\nlayers (dyn).\nstages (serve).\n'
           'namespace s produce (dyn).\ntype bed {b1} open.\npred free(bed) : s.\npred taken(bed) : s.\npred ask : s.\n'
           'stage serve {\n  %% I take it.\n  take [dyn] : ask * free(B) -o taken(B).\n}\n#init free(B) 1\n')
    (pkg / "beds.llp").write_text(src)
    man = {"program": "beds.llp", "carried": "rules", "line": "beds", "display": "beds"}
    (pkg / "domain.yaml").write_text("".join(f"{k}: {v}\n" for k, v in man.items()))
    r = subprocess.run([METISC, "--link", str(pkg)], capture_output=True, text=True, cwd=tmp_path)
    assert r.returncode == 0, r.stdout + r.stderr
    image = json.loads(next(pkg.glob("build/*/image.json")).read_text())
    dom = Domain("beds", pkg, man)
    assert program_key(dom) == image["members"][0]["wire_key"]
    (pkg / "beds.llp").write_text(src.replace("ask * free(B)", "ask * $free(B)"))
    assert program_key(dom) != image["members"][0]["wire_key"]
