# ABOUTME: Tests of the pool inputs build.py reads: unused_stems.txt from the pinned checkout gives the recorded bytes,
# ABOUTME: an assets listing drives fetch_member to a member's exact bytes, and only strict-clean rewordings are kept.
"""Run: uv run --no-project --with numpy --with defusedxml --with rapidfuzz --with pytest python -m pytest
test_unused_pool.py (the stems test needs LIBERO_PLUS_REPO at 4976dc30)."""

import hashlib
import zipfile

import assets_listing
import gates
import paths
import pytest
import unused_pool as up

UNUSED_STEMS_SHA256 = "2a2dfcddbeaa06341b76e86072d853418b9bfd2d04179187c65504ae5ebfdff5"  # the file the draws read
UNUSED_FILES = 2720


@pytest.mark.skipif(not (paths.LIBERO_PLUS_REPO / "libero").exists(), reason="set LIBERO_PLUS_REPO")
def test_unused_stems_from_the_pinned_checkout_are_the_recorded_file():
    repo = paths.LIBERO_PLUS_REPO
    rows = up.shipped_rows(repo / "libero/libero/bddl_files", up.resolve_test_cases(up.load_task_map(repo)))
    text = up.unused_stems(rows)
    assert len(text.splitlines()) == UNUSED_FILES
    assert hashlib.sha256(text.encode()).hexdigest() == UNUSED_STEMS_SHA256


def test_a_listing_entry_fetches_the_member_bytes(tmp_path, monkeypatch):
    member = b"<mujoco>" + b"scene " * 500 + b"</mujoco>"
    zpath = tmp_path / "assets.zip"
    with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("LIBERO-plus/assets/scenes/a.xml", b"other")
        z.writestr("LIBERO-plus/assets/scenes/b.xml", member)
    blob = zpath.read_bytes()
    monkeypatch.setattr(up, "http_range", lambda _url, a, b: blob[a : b + 1])
    entry = next(e for e in assets_listing.listing(zpath) if e["name"].endswith("b.xml"))
    assert entry["meth"] == up.ZIP_DEFLATE
    assert up.fetch_member(entry, tmp_path / "out/b.xml") == member
    assert (tmp_path / "out/b.xml").read_bytes() == member


def test_only_unused_non_copy_strict_clean_rewordings_are_listed():
    far, near = {"exact": False, "dist": 0.5}, {"exact": False, "dist": 0.1}
    clean = {"overlap": {"train.jsonl": far, gates.TEST_TEXT_KEY: far}}
    near_test = {"overlap": {"train.jsonl": far, gates.TEST_TEXT_KEY: near}}

    def row(file, used=False, copy_file=False, feat=clean, factor="language"):
        return {"suite": "libero_goal", "file": file, "factor": factor, "used": used, "copy_file": copy_file,
                "feat": feat}

    rows = [
        row("t_language_2.bddl"),
        row("t_language_1.bddl"),
        row("t_language_3.bddl", used=True),
        row("t_language_4 copy.bddl", copy_file=True),
        row("t_language_5.bddl", feat=near_test),
        row("t_light_6.bddl", factor="light"),
    ]
    assert gates.clean_language_stems(rows) == ["libero_goal/t_language_1", "libero_goal/t_language_2"]
