"""An outcome a rule produces with no request open (a host's write failed after the call was answered) answers
nobody, and is still that outcome: the event carries it as its status, so what tells it says not done, never noticed
(nina's narration-heldout: write_failed was told as [noticed]). A done with none stays a plain event; an outcome that
answers a request is a result, as before. The Go twin: metis-runtime dagent TestAnOutcomeNobodyAskedForIsStillThatOutcome."""
from types import SimpleNamespace as Ev

import pytest

from metis.domain.replier import Replier
from metis.domain.reply import reply


def _replier():
    return Replier("agenda", {"write_failed": "It did not reach {C}, so it is not done.", "put_it": "I put it on {C}."},
                   {"done": "done", "refused": "refused", "failed": "failed"}, {"cmd_event"})


def test_an_outcome_nobody_asked_for_is_still_that_outcome():
    r = _replier()
    [f] = r.fired(Ev(name="write_failed[C=shopping]", consume=["unwritten(shopping)"], produce={"failed(agenda)": 1}),
                  1, 1, {})
    assert (f["kind"], f.get("status"), f.get("id")) == ("event", "failed", None)
    assert f["reason"] == "It did not reach shopping, so it is not done"
    [d] = r.fired(Ev(name="put_it[C=shopping]", consume=[], produce={"done(agenda)": 1}), 2, 1, {})
    assert (d["kind"], d.get("status")) == ("event", None)
    r.submitted("e1", "cmd_event(nina_cal)", "agenda")
    [a] = r.fired(Ev(name="put_it[C=nina_cal]", consume=["cmd_event(nina_cal)"], produce={"failed(agenda)": 1}),
                  3, 1, {})
    assert (a["kind"], a["id"], a["status"]) == ("result", "e1", "failed")


def test_an_events_status_is_only_a_not_done_outcome():
    with pytest.raises(ValueError):
        reply("agenda", "event", text="x", status="done")
