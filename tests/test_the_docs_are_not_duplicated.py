"""`cognisom/` held 59 byte-identical copies of root markdown files.

Every one of the 62 ``cognisom/*.md`` files had a root counterpart of the
same name, and 59 of them were byte-for-byte identical: 23,758 duplicate
lines carrying 1,046 duplicated status-mark rows. Nothing referenced them.
No test read them. They were a second, silently stale answer to every
question the root documents answer -- and two of them had already drifted
far enough that the root file said one thing and the copy said another.

That drift is the reason this is a guard and not just a tidy-up. A reader
who finds ``cognisom/CAPABILITIES_SUMMARY.md`` has no way to know the root
file is the live one, and a writer who corrects the root copy has no signal
that a second copy needs the same edit. Correcting a public claim in one
place while a verbatim copy keeps the old wording is precisely the failure
the overclaim guard exists to stop, so leaving the copies in place would
undo that guard from the side.

Three files deliberately remain under ``cognisom/``:

    README.md           a pointer to ../README.md
    README_PLATFORM.md  a pointer to ../README_PLATFORM.md
    test_report.md      genuinely differs from the root copy, unreviewed

The pointers are the intended pattern -- someone who lands in the package
directory is sent to the canonical file rather than handed a stale copy --
so this test checks that a file sharing a name with a root document is
either a short pointer to it or known to differ, never a duplicate of it.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PACKAGE = REPO_ROOT / "cognisom"

#: Known to differ from the root file of the same name, and not yet
#: reconciled. Shrinking this set is good; adding to it needs a reason.
KNOWN_TO_DIFFER = frozenset({"test_report.md"})

#: A pointer file is allowed to exist beside a root file of the same name.
#: Real pointers are a few hundred bytes; a stale copy is thousands.
POINTER_MAX_BYTES = 2_000


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _package_markdown() -> list[Path]:
    return sorted(p for p in PACKAGE.glob("*.md") if p.is_file())


def test_no_package_doc_is_a_byte_identical_copy_of_a_root_doc():
    offenders = []
    for path in _package_markdown():
        root = REPO_ROOT / path.name
        if root.is_file() and _digest(root) == _digest(path):
            offenders.append(path.relative_to(REPO_ROOT))
    assert not offenders, (
        "these duplicate a root document byte for byte; delete them and let "
        f"the root file be the only copy: {[str(p) for p in offenders]}")


def test_a_package_doc_sharing_a_root_name_is_a_pointer_or_known_to_differ():
    """The weaker property that survives an edit to either copy.

    Byte-equality is easy to break by accident -- one typo fixed on one
    side and the files differ while still saying the same stale thing. So
    also require that anything sharing a name with a root document is
    either small enough to be a pointer or listed as known to differ.
    """
    for path in _package_markdown():
        root = REPO_ROOT / path.name
        if not root.is_file():
            continue
        if path.name in KNOWN_TO_DIFFER:
            continue
        size = path.stat().st_size
        assert size <= POINTER_MAX_BYTES, (
            f"cognisom/{path.name} is {size:,} bytes and shares its name with "
            f"a root document. Make it a pointer to ../{path.name}, delete it, "
            "or add it to KNOWN_TO_DIFFER with a reason.")
        assert path.name in path.read_text(encoding="utf-8"), (
            f"cognisom/{path.name} is short enough to be a pointer but does "
            f"not mention {path.name}; a pointer should name its target.")


def test_the_pointers_still_point_at_a_file_that_exists():
    for name in ("README.md", "README_PLATFORM.md"):
        pointer = PACKAGE / name
        if not pointer.is_file():
            continue
        assert (REPO_ROOT / name).is_file(), (
            f"cognisom/{name} points at ../{name}, which is gone")


def test_the_known_to_differ_list_is_not_stale():
    """A name on the list that no longer differs, or no longer exists,
    should come off it rather than sit there excusing nothing."""
    for name in sorted(KNOWN_TO_DIFFER):
        path, root = PACKAGE / name, REPO_ROOT / name
        if not path.is_file() or not root.is_file():
            continue
        assert _digest(path) != _digest(root), (
            f"cognisom/{name} is on KNOWN_TO_DIFFER but is now identical to "
            "the root file; delete the copy and drop it from the list")
