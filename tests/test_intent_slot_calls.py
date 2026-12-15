"""A slot of the calls form names things of the world in the person's words, for the host to find (adhoc-to-rules
H3): {calls: home, many, verbs, ask}. To the model it is a string slot: the schema and the grammar are the ones
`string` makes. Its declaration is the host's to read (slots_calls; Go's twin dagent.Spec.Slots, held to this by
metis-runtime's TestTheTwinsReadACallsSlotAlike)."""
import pytest

from metis.intents import grammar, schema, slots_calls

ASK = "Which room or light should I leave as it is?"


def _spec(except_):
    return {"verbs": [{"verb": "NIGHT", "meaning": "night"}, {"verb": "AWAY", "meaning": "away"},
                      {"verb": "MOOD", "meaning": "mood"}],
            "slots": {"mood": "string", "except": except_}}


def test_a_calls_slot_is_a_string_to_the_model():
    calls = {"calls": "home", "many": True, "verbs": ["NIGHT", "AWAY"], "ask": ASK}
    assert schema(_spec(calls)) == schema(_spec("string"))
    assert grammar(_spec(calls)) == grammar(_spec("string"))
    assert slots_calls(_spec(calls)) == {"except": {"calls": "home", "many": True, "verbs": ["NIGHT", "AWAY"], "ask": ASK}}


def test_its_defaults_and_the_other_slots():
    assert slots_calls(_spec({"calls": "home"})) == {"except": {"calls": "home", "many": False, "verbs": [], "ask": ""}}
    assert slots_calls(_spec("string")) == {}  # CONTROL: a string slot is no calls slot


@pytest.mark.parametrize("bad", [
    {"calls": "garden"},
    {"calls": "home", "many": "yes please"},
    {"calls": "home", "verbs": ["SLEEP"]},
    {"calls": "home", "verbs": []},
    {"calls": "home", "ask": ""},
    {"calls": "home", "leave": True},
])
def test_a_malformed_calls_slot_is_refused(bad):
    with pytest.raises(ValueError, match="slot except"):
        schema(_spec(bad))
