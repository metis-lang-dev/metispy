"""A package linked into the catalog (a plugin's: devices/lights -> ../../nina-ha-plugin/domains/lights) is found,
once, however many links reach it (Nina, 2026-11-28)."""
import os

from metis.catalog import manifests


def test_a_linked_package_is_found_once(tmp_path):
    plugin = tmp_path / "plugin" / "domains" / "lights"
    plugin.mkdir(parents=True)
    (plugin / "domain.yaml").write_text("display: the lights\nprogram: lights.llp\n")
    (plugin / "lights.llp").write_text("")
    cat = tmp_path / "catalog"
    (cat / "devices").mkdir(parents=True)
    os.symlink(plugin, cat / "devices" / "lights")
    (cat / "workspace").mkdir()
    os.symlink(cat / "devices" / "lights", cat / "workspace" / "lights")   # a second link to the same package
    names = [d.name for d in manifests.domains(cat)]
    assert names == ["lights"]
    assert manifests.get("lights", cat).dir == plugin.resolve()


def test_a_link_loop_ends(tmp_path):
    cat = tmp_path / "catalog"
    (cat / "a").mkdir(parents=True)
    os.symlink(cat, cat / "a" / "back")   # a loop
    assert manifests.domains(cat) == []
