"""The template cache must land on the volume that survives a deploy.

Two halves have to agree, and they live sixty lines apart in the deploy
script: the directory is created and chowned in step 1, and the
container is told where to look in step 4. Either one alone is useless
-- a chowned directory nothing points at, or a pointer at a directory
that was never made and cannot be written.

That is not hypothetical. The default is
``/opt/cognisom/data/hla_templates``, a path inside the IMAGE that
nothing mounts; the probe write failed there, the builder fell back to
``~/.cache``, and because that lives in the container's own filesystem
it was discarded on every redeploy. Verified on the deployed box: the
cache resolved to ``/app/.cache/cognisom/hla_templates``, not to the
volume.

These are static checks on the script. Nothing here runs Docker.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
SCRIPT = REPO / "deploy" / "deploy-apps-server.sh"

#: Where the volume is mounted inside the container, per the -v flag.
MOUNT = "/app/data"
CACHE = f"{MOUNT}/hla_templates"


@pytest.fixture(scope="module")
def script() -> str:
    assert SCRIPT.is_file(), f"{SCRIPT} is gone"
    return SCRIPT.read_text()


def test_the_volume_is_still_mounted_where_this_file_assumes(script):
    # Everything below is keyed to /app/data. If the mount moves, these
    # tests must move with it rather than quietly checking a dead path.
    assert f'-v "$DATA_DIR:{MOUNT}"' in script, (
        f"the data volume is no longer mounted at {MOUNT}; update this "
        "file and the COGNISOM_HLA_CACHE value together")


def test_the_container_is_told_to_cache_on_the_volume(script):
    assert f"-e COGNISOM_HLA_CACHE={CACHE}" in script, (
        "the container is not told where to cache HLA templates, so it "
        "falls back to ~/.cache inside the container and loses every "
        "template on redeploy")


def test_the_cache_directory_is_created_with_the_other_volume_dirs(script):
    match = re.search(r'mkdir -p "\$DATA_DIR"/\{([^}]*)\}', script)
    assert match, "the volume mkdir line changed shape; re-read it"
    made = {name.strip() for name in match.group(1).split(",")}
    assert "hla_templates" in made, (
        f"hla_templates is not created with the other volume directories "
        f"({sorted(made)}), so the container is pointed at a path that "
        "may not exist and that root may own")


def test_the_cache_directory_is_inside_what_gets_chowned(script):
    # mkdir alone is not enough: the directory is made by root and the
    # container runs as RUNTIME_UID. Only the chown makes it writable,
    # and that is what the builder's probe write actually tests.
    assert re.search(r'chown -R "\$\{RUNTIME_UID\}:\$\{RUNTIME_GID\}"[^\n]*'
                     r'"\$DATA_DIR"', script), (
        "$DATA_DIR is no longer chowned to the runtime uid, so every "
        "directory under it -- the template cache included -- is root's "
        "and the container cannot write to any of them")


def test_the_cached_path_is_under_the_mount_not_merely_near_it(script):
    """A value like /app/data-hla or /app/dataX would satisfy a careless
    substring check and still not be on the volume."""
    found = re.search(r"-e COGNISOM_HLA_CACHE=(\S+)", script)
    assert found, "COGNISOM_HLA_CACHE is not passed to the container"
    value = found.group(1).rstrip("\\").strip()
    assert value.startswith(MOUNT + "/"), (
        f"{value!r} is not inside the mounted volume {MOUNT!r}, so it "
        "will not survive a redeploy")
