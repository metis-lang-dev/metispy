"""The prune (metis-lang spec 21 §11) from source: a member the image pruned is grounded here without what it dropped,
so its key is the one the image linked. Over metis-lang's corpus/prune (the sibling checkout, as the parity job has
it); skipped without metisc or the corpus."""
import json
import shutil
from pathlib import Path

import pytest
import yaml

from metis.catalog import image as I
from metis.catalog.manifests import Domain
from metis.kernel import artifact
from metis.kernel.nets import program_key

PRUNE = Path(__file__).resolve().parents[2] / "metis-lang" / "corpus" / "prune"

pytestmark = pytest.mark.skipif(not I.metisc() or not (PRUNE / "tree" / "composition.yaml").is_file(),
                                reason="no metisc, or no metis-lang corpus/prune beside metispy")


def key(path, **kw):
    doc, case, _ = artifact.served_doc(path, **kw)
    return program_key(doc.catalog.ground(dict(case["init"])))


def test_pruned_here_is_the_program_written_without_it():
    """humidifying pruned: the key of without.llp, the program written without it (metispy's grounding).
    CONTROL: not pruned, another key."""
    assert key(PRUNE / "prune.llp", pruned=["humidifying"]) == key(PRUNE / "without.llp")
    assert key(PRUNE / "prune.llp") != key(PRUNE / "without.llp")


def test_metisc_is_told_the_same(monkeypatch):
    """The bundle built here from a manifest that says what was pruned: metisc's wire is without.llp's (it was given
    the type's other members), and the sidecar lists it. CONTROL: the manifest says nothing, prune.llp's own wire."""
    monkeypatch.setenv("METISC", I.metisc())
    files = artifact.build(PRUNE / "prune.llp", manifest={"pruned": ["humidifying"]})
    assert files["ground.wire"] == artifact.build(PRUNE / "without.llp")["ground.wire"]
    assert json.loads(files["sidecar.json"])["pruned"] == ["humidifying"]
    plain = artifact.build(PRUNE / "prune.llp", manifest={})
    assert plain["ground.wire"] != files["ground.wire"] and "pruned" not in json.loads(plain["sidecar.json"])


def test_an_images_pruned_member_is_its_source(tmp_path, monkeypatch):
    """corpus/prune/tree linked by metisc: its member g, humidifying pruned (its port acts on no humidifier), is the
    program its source compiles to here once the image's pruned list is applied: no key mismatch. CONTROL: the list
    ignored, g's key differs."""
    d = tmp_path / "tree"
    shutil.copytree(PRUNE / "tree", d)
    monkeypatch.setenv("METIS_HOME", str(PRUNE.parents[1]))
    img = I.image(I.build(d))
    assert json.loads((img.bundle("g") / "sidecar.json").read_text())["pruned"] == ["humidifying"]

    def get(n):   # a member's package; the generated director's is its bundle
        at = img.bundle(n) if img.generated(n) else d / n
        return Domain(n, at, yaml.safe_load((at / "domain.yaml").read_text()))
    assert [m for m, _, _ in I.key_mismatches(img, get) if m == "g"] == []
    assert I.program_key(get("g"), []) != img.member("g")["wire_key"]
