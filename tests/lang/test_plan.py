"""plan GOAL (metis.lang.plan) and whatif with an atom that has arguments: on small catalogs of their own."""
import io
import textwrap

from metis.lang.repl import Repl

SANDBOX = textwrap.dedent("""\
    catalog plan_test 1.
    layers (dyn).
    stages (act).
    types (deed class quality level).
    type deed {begin add}.
    type class {dehumidifying airing entry cooking meal food}.
    type quality {humidity}.
    type level {low fair high}.
    bwd against(class, quality, level).
    bwd uses(class, class).
    bwd before(class, class).
    against(dehumidifying, humidity, high).
    uses(cooking, food).
    before(cooking, meal).
    namespace plan produce (dyn).
    pred option(deed, class) : plan.
    pred did(deed, class) : plan.
    pred level_is(quality, level) : plan.
    pred short(class) : plan.
    pred have(class) : plan.
    pred made(class) : plan.
    pred asker(class) : plan.
    stage act {
      %% Begin a {K}: it works against {Q} being {L}.
      fix [dyn] : option(begin, K) * against(K, Q, L) * level_is(Q, L) -o level_is(Q, fair) * did(begin, K).
      %% Add an entry: the {S} is there again.
      buy [dyn] : option(add, entry) * short(S) -o have(S) * did(add, entry).
      %% Begin a {K}: it uses up the {S}.
      make [dyn] : option(begin, K) * uses(K, S) * have(S) -o made(K) * did(begin, K).
      %% Begin a {N}: it follows the {K}.
      then [dyn] : option(begin, N) * before(K, N) * made(K) -o made(N) * did(begin, N).
    }
    """)


def shell(tmp_path, text=SANDBOX):
    f = tmp_path / "sandbox.llp"
    f.write_text(text)
    out = io.StringIO()
    r = Repl(f, seed=1, stdout=out)

    def say(line):
        out.truncate(0)
        out.seek(0)
        r.onecmd(line)
        return out.getvalue()
    return r, say


def test_plan_finds_the_steps_in_order_and_leaves_the_session(tmp_path):
    r, say = shell(tmp_path)
    say("assert short(food)")
    before = dict(r.counts), len(r.fired), r.shelf
    got = say("plan made(meal) with add:entry begin:cooking begin:meal")
    assert "REACHABLE" in got
    steps = [l.split(".", 1)[1].split("—")[0].strip() for l in got.splitlines() if l.strip()[:2] in ("1.", "2.", "3.")]
    assert steps == ["add entry", "begin cooking", "begin meal"], got
    assert "assumes, by her rules: Add an entry: the food is there again." in got
    assert "the session's world: unchanged" in got
    assert (dict(r.counts), len(r.fired), r.shelf) == before


def test_plan_says_what_is_lacking_not_just_impossible(tmp_path):
    r, say = shell(tmp_path)
    say("assert short(food)")
    got = say("plan made(meal) with begin:cooking begin:meal")
    assert "NOT REACHABLE" in got
    assert "the deed 'add entry' is not among the options" in got, got
    assert "unchanged" in got


def test_plan_control_the_goal_already_true_needs_no_deed_of_another_kind(tmp_path):
    r, say = shell(tmp_path)
    say("assert level_is(humidity,high)")
    got = say("plan level_is(humidity,fair) with begin:dehumidifying begin:airing")
    assert "1. begin dehumidifying" in got and "airing" not in got.split("REACHABLE")[1], got


def test_plan_alternatives_are_distinct_and_not_ranked(tmp_path):
    text = SANDBOX.replace("against(dehumidifying, humidity, high).",
                           "against(dehumidifying, humidity, high). against(airing, humidity, high).")
    r, say = shell(tmp_path, text)
    say("assert level_is(humidity,high)")
    got = say("plan level_is(humidity,fair) with begin:dehumidifying begin:airing")
    assert "Alternative 1 (not ranked)" in got and "alternatives, not ranked" in got, got
    firsts = [l.strip() for l in got.splitlines() if l.strip().startswith("1.")]
    assert len(set(firsts)) == 2, firsts


def test_plan_refuses_without_effect_rules(tmp_path):
    r, say = shell(tmp_path, "catalog nothing 1.\nlayers (dyn).\nstages (act).\nnamespace n produce (dyn).\n"
                   "pred a : n.\npred b : n.\nstage act {\n  %% A b.\n  r [dyn] : a -o b.\n}\n")
    assert "no effect rules" in say("plan b")


def test_whatif_takes_an_atom_with_arguments(tmp_path):
    text = textwrap.dedent("""\
        catalog wet 1.
        layers (dyn).
        stages (act).
        types (thing sphere).
        type thing {rain}.
        type sphere {outside here}.
        namespace w produce (dyn).
        pred at(thing, sphere) : w.
        pred wet : w.
        pred tick : w.
        stage act {
          %% It rains outside: it is wet.
          r [dyn] : at(rain, outside) -o wet.
          %% A tick.
          t [dyn] : tick -o tick.
        }
        """)
    r, say = shell(tmp_path, text)
    say("assert tick")
    say("run 2")
    got = say("whatif 0 do(+at(rain,outside)) query wet 3")
    assert "usage" not in got, got
    assert "did not apply" not in got, got
    assert r.shelf is None


def test_whatif_split_balances_parentheses():
    s = Repl._whatif_split("3 do(+at(rain,outside)) do(~r) query wet @2")
    assert s == {"k": "3", "dos": ["+at(rain,outside)", "~r"], "mode": "query", "rest": "wet @2"}
    assert Repl._whatif_split("3 do(+at(rain,outside) query wet") is None
    assert Repl._whatif_split("3 query wet") is None
