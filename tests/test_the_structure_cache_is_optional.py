"""Losing the template cache must cost a re-fetch, not the feature.

The cache lives under ``/opt/cognisom`` by default, which exists on the
deployed box and on no developer's machine. ``TargetStructureBuilder``
called ``mkdir(parents=True)`` on it in ``__init__`` with no guard, so
merely CONSTRUCTING a builder raised::

    PermissionError: [Errno 13] Permission denied: '/opt/cognisom'

and the dashboard caught that and printed "Failed to build structure",
which reads as though the structure could not be built rather than as
though a directory could not be made. Every allele failed identically,
including the ten with a perfectly good crystal template.

These tests pin the property the fix establishes: an unusable cache
degrades to re-fetching, and never to an exception. They are written
against directories this process genuinely cannot write to, not against
a stubbed ``mkdir``, because the bug was in what the filesystem does.
"""

from __future__ import annotations

import os
import pathlib

import pytest

from cognisom.genomics.target_structure import (
    TargetStructureBuilder,
    _usable_cache_dir,
)

pytestmark = pytest.mark.skipif(
    os.geteuid() == 0,
    reason="root ignores the mode bits these tests rely on")


@pytest.fixture
def unwritable(tmp_path):
    """A directory this process may read and may not write into."""
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0o500)
    try:
        yield locked
    finally:
        locked.chmod(0o700)      # so tmp_path cleanup can remove it


class _Neo:
    """A neoantigen on an allele with no template, so no network is
    needed: the builder goes straight to the peptide-only path."""

    peptide = "SLIPFVQLL"
    best_hla_allele = "HLA-Z*99:99"
    source_gene = "PMS2"
    mutation = "P246L"
    mutation_position_in_peptide = 3
    wild_type_peptide = "SLIPFVQLL"
    binding_affinity_nm = 15.0
    wt_binding_affinity_nm = 725.0
    variant_id = "PMS2_P246L"


# ── choosing a directory ─────────────────────────────────────────────

def test_a_writable_preference_is_used_as_given(tmp_path):
    wanted = tmp_path / "templates"
    assert _usable_cache_dir(wanted) == wanted
    assert wanted.is_dir()


def test_an_unwritable_preference_falls_back_rather_than_raising(unwritable):
    got = _usable_cache_dir(unwritable / "templates")
    assert got != unwritable / "templates"
    # The fallback is the user cache, which is writable in any normal
    # environment; if it were not, None is also a correct answer.
    assert got is None or os.access(got, os.W_OK)


def test_a_directory_that_exists_but_rejects_writes_is_not_accepted(
        unwritable, monkeypatch):
    # mkdir(exist_ok=True) SUCCEEDS on a directory that is already there
    # and owned by someone else, so "mkdir worked" is not evidence the
    # cache is usable. The probe write is what settles it.
    monkeypatch.setattr(pathlib.Path, "home", lambda: unwritable)
    assert _usable_cache_dir(unwritable) is None


def test_no_usable_directory_anywhere_gives_none_not_an_exception(
        unwritable, monkeypatch):
    monkeypatch.setattr(pathlib.Path, "home", lambda: unwritable)
    assert _usable_cache_dir(unwritable / "templates") is None


def test_the_probe_file_is_not_left_behind(tmp_path):
    got = _usable_cache_dir(tmp_path / "templates")
    assert list(got.iterdir()) == [], (
        f"the write probe was left in the cache: {list(got.iterdir())}")


# ── the builder survives it ──────────────────────────────────────────

def test_constructing_a_builder_with_an_unwritable_cache_does_not_raise(
        unwritable, monkeypatch):
    monkeypatch.setattr(pathlib.Path, "home", lambda: unwritable)
    builder = TargetStructureBuilder(cache_dir=unwritable / "templates")
    assert builder._cache_dir is None


def test_a_builder_with_no_cache_still_returns_a_structure(
        unwritable, monkeypatch):
    monkeypatch.setattr(pathlib.Path, "home", lambda: unwritable)
    builder = TargetStructureBuilder(cache_dir=unwritable / "templates")
    structure = builder.build(_Neo())
    assert structure.pdb_text, (
        "no coordinates came back, so the page has nothing to draw -- "
        "which is the failure this whole file is about")
    assert structure.method == "peptide_only"
    assert structure.peptide_is_modelled is True


def test_clearing_a_cache_that_does_not_exist_is_not_an_error(
        unwritable, monkeypatch):
    monkeypatch.setattr(pathlib.Path, "home", lambda: unwritable)
    builder = TargetStructureBuilder(cache_dir=unwritable / "templates")
    builder.clear_cache()        # must not raise on a None cache


def test_a_builder_with_a_cache_writes_into_it(tmp_path):
    builder = TargetStructureBuilder(cache_dir=tmp_path / "templates")
    assert builder._cache_dir == tmp_path / "templates"
    # The peptide-only path caches nothing, so this asserts the
    # directory is wired up, not that a file appears.
    assert builder.build(_Neo()).pdb_text
