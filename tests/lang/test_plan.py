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


# -- claudia's review (s-9a011d4b review/plan-review.md): each repro with its control ------------------------

GATED = textwrap.dedent("""\
    catalog plan_gated 1.
    layers (dyn).
    stages (act).
    types (deed class quality level role).
    type deed {begin end add lower}.
    type class {washing cleaning cleaner cooking rain music entry food c1 c2 c3 c4 c5 c6 c7 c8 c9}.
    type quality {humidity}.
    type level {low fair high}.
    type role {owner guest nina}.
    bwd uses(class, class).
    bwd pushes(class, quality, level).
    bwd may(role, deed).
    bwd barred(role, deed).
    bwd mild(deed).
    bwd lasting(deed).
    bwd before(class, class).
    uses(washing, cleaner). uses(cleaning, cleaner).
    pushes(cooking, humidity, high). pushes(rain, humidity, high). pushes(music, humidity, high).
    may(owner, add). barred(guest, add). may(nina, add). may(nina, begin).
    mild(add). lasting(begin).
    before(c1, c2). before(c2, c3). before(c3, c4). before(c4, c5). before(c5, c6). before(c6, c7). before(c7, c8).
    before(c8, c9).
    namespace plan produce (dyn).
    pred option(deed, class) : plan.
    pred did(deed, class) : plan.
    pred have(class) : plan.
    pred short(class) : plan.
    pred made(class) : plan.
    pred at(class) : plan.
    pred level_is(quality, level) : plan.
    pred why(quality, level) : plan.
    pred cause(quality, level, class) : plan.
    pred asker(role) : plan.
    pred asked(deed, class) : plan.
    pred idea(deed, class) : plan.
    pred go(deed, class) : plan.
    pred turned_away(deed, class) : plan.
    pred propose(deed, class) : plan.
    pred suggest(deed, class) : plan.
    stage act {
      %% Begin a {K}: it uses up the {S}.
      zz_make [dyn] : option(begin, K) * uses(K, S) * have(S) -o made(K) * did(begin, K).
      %% Begin a {N}: it follows the {K}.
      zz_then [dyn] : option(begin, N) * before(K, N) * made(K) -o made(N) * did(begin, N).
      %% End the {K}: what it pushes goes with it.
      zz_stop [dyn] : option(end, K) * at(K) * pushes(K, Q, L) * level_is(Q, L) -o level_is(Q, fair) * did(end, K).
      %% Lower the {K}: what it pushes eases; it goes on.
      zz_lower [dyn] : option(lower, K) * $at(K) * pushes(K, Q, L) * level_is(Q, L) -o level_is(Q, fair) * did(lower, K).
      %% Add an entry: the {S} is there again.
      zz_buy [dyn] : option(add, entry) * short(S) -o have(S) * did(add, entry).
      %% {Q} is {L}: a {C} is going on.
      local [dyn] : $why(Q, L) * $at(C) * pushes(C, Q, L) -o cause(Q, L, C).
      %% Allowed.
      admit [dyn] : asked(D, K) * $asker(R) * may(R, D) * mild(D) -o go(D, K).
      %% Barred.
      bar [dyn] : asked(D, K) * $asker(R) * barred(R, D) -o turned_away(D, K).
      %% Hers, mild.
      own [dyn] : idea(D, K) * may(nina, D) * mild(D) -o propose(D, K).
      %% Hers, lasting.
      own_lasting [dyn] : idea(D, K) * may(nina, D) * lasting(D) -o suggest(D, K).
    }
    """)

DECL = textwrap.dedent("""\
    self: nina
    roles:
      - {rule: admit, role: R, deed: D, class: K}
      - {rule: own, role: nina, deed: D, class: K}
      - {rule: own_lasting, role: nina, deed: D, class: K}
    asker: "asker({R})"
    gate:
      ask: "asked({D},{K})"
      answers: [["turned_away({D},{K})", "turned away"], ["go({D},{K})", "go"]]
      none: "no answer"
    own:
      ask: "idea({D},{K})"
      answers: [["propose({D},{K})", "propose: she may do it herself"], ["suggest({D},{K})", "suggest: a person decides"]]
      none: "no answer"
    causes:
      removes: [end, lower]
      level: "level_is({Q},{L})"
      ask: "why({Q},{L})"
      other: ["cause({Q},{L},{C})"]
    """)


def gated(tmp_path, seed=1, decl=True):
    f = tmp_path / "sandbox.llp"
    f.write_text(GATED)
    if decl:
        (tmp_path / "plan.yaml").write_text(DECL)
    out = io.StringIO()
    r = Repl(f, seed=seed, stdout=out)

    def say(line):
        out.truncate(0)
        out.seek(0)
        r.onecmd(line)
        return out.getvalue()
    return r, say


def test_1_the_answer_does_not_depend_on_the_seed(tmp_path):
    """One cleaner, washing and cleaning offered: a plan exists at every seed (a sampled run spent the cleaner
    on cleaning in 6 of 12). Control: only washing offered."""
    for seed in range(1, 13):
        _, say = gated(tmp_path, seed)
        say("assert have(cleaner)")
        got = say("plan made(washing) with begin:washing begin:cleaning")
        assert "REACHABLE. Plan:" in got and "1. begin washing" in got, (seed, got)
        _, say = gated(tmp_path, seed)
        say("assert have(cleaner)")
        assert "1. begin washing" in say("plan made(washing) with begin:washing"), seed


def test_1_not_reachable_only_when_the_search_is_exhausted(tmp_path):
    _, say = gated(tmp_path)
    got = say("plan made(washing) with begin:washing")
    assert "NOT REACHABLE from here within 30 steps" in got and "(cut at the bound)" not in got, got


def test_2_ending_one_cause_is_not_enough_while_another_holds(tmp_path):
    _, say = gated(tmp_path)
    for a in ("at(cooking)", "at(rain)", "level_is(humidity,high)"):
        say(f"assert {a}")
    got = say("plan level_is(humidity,fair) with end:cooking")
    assert "NOT REACHABLE" in got and "a rain" in got and "still pushes it" in got, got
    _, say = gated(tmp_path)                                    # control: cooking the only cause
    for a in ("at(cooking)", "level_is(humidity,high)"):
        say(f"assert {a}")
    assert "1. end cooking" in say("plan level_is(humidity,fair) with end:cooking")


def test_3_the_gate_asks_exactly_the_planned_role(tmp_path):
    _, say = gated(tmp_path)
    say("assert asker(owner)")
    say("assert short(food)")
    assert "1. add entry  — turned away" in say("plan have(food) with add:entry as guest")
    _, say = gated(tmp_path)                                    # control: no asker in the session
    say("assert short(food)")
    assert "1. add entry  — turned away" in say("plan have(food) with add:entry as guest")
    _, say = gated(tmp_path)                                    # control: the owner may
    say("assert short(food)")
    assert "1. add entry  — go" in say("plan have(food) with add:entry as owner")


def test_4_her_own_step_is_her_idea_never_consent(tmp_path):
    _, say = gated(tmp_path)
    say("assert have(cleaner)")
    got = say("plan made(washing)")
    assert "1. begin washing  — suggest: a person decides" in got, got
    assert "nothing against it" not in got and "asked" not in got.split("Plan:")[1].split("(each")[0]
    _, say = gated(tmp_path)                                    # control: a mild deed of hers
    say("assert short(food)")
    assert "1. add entry  — propose: she may do it herself" in say("plan have(food)")


def test_5_a_goal_already_so_needs_no_step(tmp_path):
    _, say = gated(tmp_path)
    say("assert made(washing)")
    got = say("plan made(washing)")
    assert "already so: no step is needed" in got and "NOT REACHABLE" not in got, got


def test_the_seven_step_cap_is_said(tmp_path):
    _, say = gated(tmp_path)
    say("assert made(c1)")
    got = say("plan made(c9) " + "with " + " ".join(f"begin:c{i}" for i in range(2, 10)))
    assert "8. begin c9" in got and "8 steps, more than 7: too long to offer as one plan" in got, got
    _, say = gated(tmp_path)                                    # control: seven steps, no note
    say("assert made(c2)")
    got = say("plan made(c9) " + "with " + " ".join(f"begin:c{i}" for i in range(3, 10)))
    assert "7. begin c9" in got and "more than 7" not in got, got


def test_no_declaration_is_said_and_asks_no_gate(tmp_path):
    _, say = gated(tmp_path, decl=False)
    say("assert short(food)")
    got = say("plan have(food) with add:entry")
    assert "no plan.yaml beside the catalog" in got and "1. add entry\n" in got, got


# -- review 2 (review/plan-review-2.md) -----------------------------------------------------------------------

def test_two_occurrences_of_one_class_are_two_causes(tmp_path):
    """Two musics: ending or lowering one leaves the other pushing it. Control: one music, one step."""
    for deed in ("end", "lower"):
        _, say = gated(tmp_path)
        say("assert at(music) 2")
        say("assert level_is(humidity,high)")
        got = say(f"plan level_is(humidity,fair) with {deed}:music")
        assert "NOT REACHABLE" in got and "another music" in got, (deed, got)
        _, say = gated(tmp_path)
        say("assert at(music)")
        say("assert level_is(humidity,high)")
        got = say(f"plan level_is(humidity,fair) with {deed}:music")
        assert f"1. {deed} music" in got and "another" not in got, (deed, got)


def test_the_default_role_is_the_declarations_self(tmp_path):
    _, say = gated(tmp_path)
    say("assert short(food)")
    assert "(as nina; " in say("plan have(food)")
    bare = tmp_path / "bare"
    bare.mkdir()
    _, say = gated(bare, decl=False)                            # control: no declaration, no role
    say("assert short(food)")
    got = say("plan have(food) with add:entry")
    assert "(no role; " in got and "nina" not in got, got
