"""A deploy check has to read what the page rendered, not that it answered.

``curl`` on any ``?page=`` of the dashboard returns one HTML shell with a
200, whether the page exists, renders, or raises on its first line. The
content arrives afterwards over a websocket. ``scripts/live_probe.py``
opens that socket and reads it, and was written from scratch three times
before it was committed.

These tests never touch the network. They are about the three ways a
probe like this reports a clean page that was not one, each of which the
scratch versions were exposed to:

* an unset protobuf enum reads as zero, and zero is FINISHED_SUCCESSFULLY;
* an abandoned run's output is still on the socket when the real run
  starts;
* the app routes an unknown page name to the landing page, which renders
  perfectly.
"""

from __future__ import annotations

import ast
import importlib.util
import sys
from pathlib import Path

import pytest
from streamlit.proto.ForwardMsg_pb2 import ForwardMsg

REPO = Path(__file__).resolve().parent.parent
SCRIPT = REPO / "scripts" / "live_probe.py"

_spec = importlib.util.spec_from_file_location("live_probe", SCRIPT)
probe = importlib.util.module_from_spec(_spec)
sys.modules["live_probe"] = probe          # dataclasses resolve via sys.modules
_spec.loader.exec_module(probe)


# ── messages, as the site sends them ────────────────────────────────

def _markdown(body: str) -> bytes:
    msg = ForwardMsg()
    msg.delta.new_element.markdown.body = body
    return msg.SerializeToString()


def _exception(kind: str, message: str, warning: bool = False) -> bytes:
    msg = ForwardMsg()
    msg.delta.new_element.exception.type = kind
    msg.delta.new_element.exception.message = message
    msg.delta.new_element.exception.is_warning = warning
    return msg.SerializeToString()


def _video(url: str) -> bytes:
    msg = ForwardMsg()
    msg.delta.new_element.video.url = url
    return msg.SerializeToString()


def _finished(status: int) -> bytes:
    msg = ForwardMsg()
    msg.script_finished = status
    return msg.SerializeToString()


def _new_session() -> bytes:
    msg = ForwardMsg()
    msg.new_session.SetInParent()
    return msg.SerializeToString()


def _run(*messages: bytes, query: str = "page=cells"):
    rendered = probe.Rendered(query)
    ended = [probe.fold(rendered, raw) for raw in messages]
    return rendered, ended


# ── the enum that reads as success when it is absent ────────────────

def test_a_message_that_says_nothing_about_finishing_does_not_finish_the_run():
    """The trap that makes a naive probe pass on its first byte."""
    raw = _markdown("hello")
    msg = ForwardMsg()
    msg.ParseFromString(raw)
    assert msg.script_finished == probe.FINISHED_OK, (
        "the premise: an unset enum reads as FINISHED_SUCCESSFULLY, so "
        "comparing it without asking which field is set proves nothing")

    rendered, ended = _run(raw)
    assert ended == [False]
    assert rendered.finished is None
    assert not rendered.ok, "a page that never reported finishing is not ok"


def test_a_clean_run_is_ok_and_keeps_its_text_in_order():
    rendered, ended = _run(
        _new_session(), _markdown("first"), _markdown("second\nthird"),
        _finished(ForwardMsg.FINISHED_SUCCESSFULLY))
    assert ended == [False, False, False, True]
    assert rendered.ok
    assert rendered.lines() == ["first", "second", "third"]


def test_a_page_that_times_out_mid_render_is_not_ok():
    rendered, _ = _run(_new_session(), _markdown("half a page"))
    assert rendered.finished is None
    assert not rendered.ok


# ── failures the script still "finishes successfully" from ──────────

def test_an_exception_fails_a_page_whose_script_finished_successfully():
    """Streamlit renders the traceback and reports a successful run."""
    rendered, _ = _run(
        _new_session(), _markdown("header"),
        _exception("KeyError", "'calibration-choice'"),
        _finished(ForwardMsg.FINISHED_SUCCESSFULLY))
    assert rendered.finished == probe.FINISHED_OK
    assert rendered.exceptions == ["KeyError: 'calibration-choice'"]
    assert not rendered.ok


def test_a_warning_is_reported_but_does_not_fail_the_page():
    rendered, _ = _run(
        _new_session(),
        _exception("DeprecationWarning", "use width", warning=True),
        _finished(ForwardMsg.FINISHED_SUCCESSFULLY))
    assert rendered.warnings == ["DeprecationWarning: use width"]
    assert rendered.ok


def test_a_compile_error_ends_the_run_and_fails_it():
    rendered, ended = _run(
        _new_session(), _finished(ForwardMsg.FINISHED_WITH_COMPILE_ERROR))
    assert ended[-1] is True, "there is nothing more coming; stop waiting"
    assert not rendered.ok


# ── the run that was abandoned ──────────────────────────────────────

def test_an_abandoned_run_does_not_leak_into_the_one_that_replaced_it():
    """A rerun requested mid-run ends the first run early.

    What that first run sent must not be charged to the page: not its
    exception, and not its text a second time.
    """
    rendered, ended = _run(
        _new_session(), _markdown("stale"), _video("/media/stale.mp4"),
        _exception("RuntimeError", "from the abandoned run"),
        _finished(ForwardMsg.FINISHED_EARLY_FOR_RERUN),
        _new_session(), _markdown("fresh"), _video("/media/fresh.mp4"),
        _finished(ForwardMsg.FINISHED_SUCCESSFULLY))
    assert ended[4] is False, "an early finish is not the end; keep reading"
    assert ended[-1] is True
    assert rendered.ok
    assert rendered.texts == ["fresh"]
    assert rendered.media == ["/media/fresh.mp4"]


# ── the page that was never there ───────────────────────────────────

def _page(query: str, *texts: str):
    rendered = probe.Rendered(query)
    rendered.texts.extend(texts)
    rendered.finished = probe.FINISHED_OK
    return rendered


def test_an_unknown_page_name_is_caught_as_the_landing_page():
    """``cell`` for ``cells`` rendered clean -- of the wrong page."""
    landing = _page("", "hero", "what it is")
    assert probe.fell_through(_page("page=cell", "hero", "what it is"), landing)
    assert not probe.fell_through(_page("page=cells", "the cells"), landing)


def test_the_landing_page_is_not_accused_of_being_itself():
    landing = _page("", "hero", "what it is")
    assert not probe.fell_through(_page("", "hero", "what it is"), landing)
    assert not probe.fell_through(
        _page("utm_source=x", "hero", "what it is"), landing), (
        "a query that names no page is the landing page legitimately")


def test_a_reference_that_failed_to_render_accuses_nothing():
    """Two empty pages are equal. That is not evidence of a fall-through;
    the empty page fails on its own account, for not finishing."""
    assert not probe.fell_through(_page("page=cells"), _page(""))
    assert not probe.fell_through(_page("page=cells", "the cells"), None)


def test_the_app_still_sends_an_unknown_page_to_the_landing_page():
    """The premise of the guard above, read from the router itself.

    Every public page is dispatched by an ``if`` that ends in
    ``st.stop()``; an unknown name matches none of them and execution
    carries on into the landing page. If the app ever answers an unknown
    page with an error instead, this fails and the guard can go.
    """
    app = (REPO / "cognisom" / "dashboard" / "app.py").read_text()
    lookup = 'if _query.get("page") in _PUBLIC_PAGES:'
    assert lookup in app
    after = app.split(lookup, 1)[1]
    block, rest = after.split("st.stop()", 1)
    assert "else" not in block, (
        "the public-page dispatch grew an else branch; an unknown page may "
        "no longer fall through to landing")
    assert "PUBLIC LANDING PAGE" in rest


# ── naming a page, and what the probe is allowed to need ────────────

def test_a_page_name_becomes_the_query_a_browser_would_send():
    assert probe.page_to_query("landing") == ""
    assert probe.page_to_query("") == ""
    assert probe.page_to_query("cells") == "page=cells"
    assert probe.page_to_query("page=cells&x=1") == "page=cells&x=1"


def test_the_probe_needs_nothing_that_requirements_does_not_install():
    """The scratch versions imported ``websockets``, which is in no
    requirements file here -- they ran only in one hand-built venv.
    tornado comes with Streamlit; certifi comes with requests.
    """
    allowed = set(sys.stdlib_module_names) | {"streamlit", "tornado", "certifi"}
    tree = ast.parse(SCRIPT.read_text())
    roots = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            roots.add((node.module or "").split(".")[0])
    assert roots <= allowed, f"unexpected dependency: {sorted(roots - allowed)}"


# ── the verdict, end to end, with the network replaced ──────────────

def _serve(pages, served=()):
    """A stand-in for ``render`` that answers from a dict of pages."""
    async def render(host, query, timeout=90.0, media=False):
        return pages[query], list(served) if media else []
    return render


@pytest.mark.parametrize("argv, expected", [
    (["cells"], 0),
    (["landing", "cells"], 0),
    (["cells", "--expect", "the cells"], 0),
    (["cells", "--expect", "not on the page"], 1),
    (["cell"], 1),                       # falls through to landing
    (["broken"], 1),                     # rendered an exception
])
def test_the_exit_status_is_the_verdict(monkeypatch, capsys, argv, expected):
    broken = _page("page=broken", "header")
    broken.exceptions.append("KeyError: 'x'")
    pages = {
        "": _page("", "hero"),
        "page=cells": _page("page=cells", "the cells"),
        "page=cell": _page("page=cell", "hero"),
        "page=broken": broken,
    }
    monkeypatch.setattr(probe, "render", _serve(pages))
    assert probe.main(argv) == expected
    out = capsys.readouterr().out
    assert ("FAILED" in out) == bool(expected)


def test_a_file_the_site_does_not_serve_byte_for_byte_fails(
        monkeypatch, tmp_path, capsys):
    import hashlib

    good = tmp_path / "demo.mp4"
    good.write_bytes(b"the committed bytes")
    stale = tmp_path / "stale.mp4"
    stale.write_bytes(b"what an old image would serve")
    served = probe.Fetched(
        "/media/abc.mp4", 200, good.stat().st_size,
        hashlib.sha256(good.read_bytes()).hexdigest())
    pages = {"": _page("", "hero"), "page=demo": _page("page=demo", "a run")}
    monkeypatch.setattr(probe, "render", _serve(pages, served=[served]))

    assert probe.main(["demo", "--expect-file", str(good)]) == 0
    assert probe.main(["demo", "--expect-file", str(stale)]) == 1
    assert "NOT SERVED" in capsys.readouterr().out


def test_media_that_does_not_answer_200_fails(monkeypatch):
    pages = {"": _page("", "hero"), "page=demo": _page("page=demo", "a run")}
    gone = probe.Fetched("/media/abc.mp4", 404, 0, "0" * 64)
    monkeypatch.setattr(probe, "render", _serve(pages, served=[gone]))
    assert probe.main(["demo", "--media"]) == 1
