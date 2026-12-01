#!/usr/bin/env python3
"""Ask a running Cognisom site what a page actually rendered.

Why this exists
---------------

``curl https://cognisom.com/?page=anything`` returns the same HTML shell
with a 200 for every page, including pages that do not exist and pages
that raise on their first line. It proves nginx is up and nothing about
the page: Streamlit sends the content afterwards, over a websocket, as
the script runs.

So the only check that a deploy rendered a page is to open that socket,
ask for the page the way a browser does, and read back what the script
produced -- the text, any exception, and the media it points at. This
probe was written from scratch three times in a scratch directory before
it was put here, which is the usual way a verification step ends up
being skipped.

Usage
-----

    python scripts/live_probe.py landing cells methods demo
    python scripts/live_probe.py cells --expect ":blue-badge[Model choice]"
    python scripts/live_probe.py methods --show "^\\[metric\\]"
    python scripts/live_probe.py demo --media \\
        --expect-file cognisom/dashboard/assets/demo_run.mp4

A page is ``landing`` (no query), a page name (``cells`` becomes
``page=cells``), or a raw query string containing ``=``.

Exit status is 0 only if every page finished its script successfully
with no exception, every ``--expect`` text was rendered by every page
probed, every media URL answered 200 (with ``--media``), and every
``--expect-file`` matched the bytes the site served. Anything else is 1.

A page name the app does not know is ALSO a failure, and that one has to
be detected rather than observed: the app routes an unknown ``?page=`` to
the landing page, which renders perfectly. Probing ``cell`` when the page
is ``cells`` therefore came back "rendered clean" -- of the wrong page.
So whenever a page is asked for by name the landing page is rendered
once as a reference, and a named page that comes back identical to it is
reported as a fall-through.

Media is fetched WHILE the socket is open, deliberately. Streamlit
serves ``/media/<id>`` only for a live session, so a fetch after the
socket closes can 404 on a page that is fine.

Needs nothing outside ``requirements.txt``: the websocket client is
tornado's, which Streamlit already depends on. The message definitions
are Streamlit's own, so run this with a Streamlit close to the version
the site runs -- a wire-format change shows up as an empty page here.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import re
import ssl
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence

from streamlit.proto.BackMsg_pb2 import BackMsg
from streamlit.proto.ForwardMsg_pb2 import ForwardMsg

#: Sent to the site. Generic on purpose: it identifies the tool, not
#: whoever is running it.
USER_AGENT = "cognisom-live-probe"

FINISHED_OK = ForwardMsg.FINISHED_SUCCESSFULLY
_RUN_IS_OVER = (ForwardMsg.FINISHED_SUCCESSFULLY,
                ForwardMsg.FINISHED_WITH_COMPILE_ERROR)


@dataclass
class Rendered:
    """What one script run sent, in the order it sent it."""

    query: str
    #: None until the script reports finishing. Compare with FINISHED_OK.
    finished: Optional[int] = None
    texts: List[str] = field(default_factory=list)
    exceptions: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    media: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.finished == FINISHED_OK and not self.exceptions

    def lines(self) -> List[str]:
        return [line for text in self.texts for line in text.split("\n")]


@dataclass
class Fetched:
    url: str
    status: int
    size: int
    sha256: str


def page_to_query(page: str) -> str:
    """``landing`` -> ``""``, ``cells`` -> ``page=cells``, ``a=b`` as is."""
    if page in ("", "landing"):
        return ""
    return page if "=" in page else f"page={page}"


def fell_through(rendered: Rendered, landing: Optional[Rendered]) -> bool:
    """True if a page asked for by name came back as the landing page.

    Only a ``page=`` query can fall through; the landing page itself, and
    a raw query that names no page, are the landing page legitimately.
    """
    if landing is None or not rendered.query.startswith("page="):
        return False
    return bool(landing.texts) and rendered.texts == landing.texts


def fold(rendered: Rendered, raw: bytes) -> bool:
    """Apply one message from the site. True once the run is over.

    Two details here are the reason this is a function with tests and
    not a loop in ``render``.

    ``script_finished`` is an enum whose zero value is
    FINISHED_SUCCESSFULLY, and an unset protobuf enum reads as zero. So
    ``msg.script_finished == 0`` is true of EVERY message, and a probe
    that tests it without first asking which field is set declares
    success on the first byte it receives.

    A page can be run more than once on one socket (a rerun requested
    mid-run ends the first early). Each run opens with ``new_session``,
    so that is where what the previous run sent is discarded -- otherwise
    an exception from an abandoned run is reported against a page whose
    final render was clean, or the text is counted twice.
    """
    msg = ForwardMsg()
    msg.ParseFromString(raw)
    kind = msg.WhichOneof("type")

    if kind == "new_session":
        rendered.texts.clear()
        rendered.exceptions.clear()
        rendered.warnings.clear()
        rendered.media.clear()
        return False

    if kind == "script_finished":
        rendered.finished = msg.script_finished
        return msg.script_finished in _RUN_IS_OVER

    if kind != "delta" or msg.delta.WhichOneof("type") != "new_element":
        return False

    element = msg.delta.new_element
    which = element.WhichOneof("type")
    if which == "markdown":
        rendered.texts.append(element.markdown.body)
    elif which == "text":
        rendered.texts.append(element.text.body)
    elif which == "heading":
        rendered.texts.append(element.heading.body)
    elif which == "alert":
        rendered.texts.append(f"[alert] {element.alert.body}")
    elif which == "metric":
        rendered.texts.append(
            f"[metric] {element.metric.label} = {element.metric.body}")
    elif which == "exception":
        entry = f"{element.exception.type}: {element.exception.message}"
        (rendered.warnings if element.exception.is_warning
         else rendered.exceptions).append(entry)
    elif which == "video":
        rendered.media.append(element.video.url)
    elif which == "audio":
        rendered.media.append(element.audio.url)
    elif which == "imgs":
        rendered.media.extend(img.url for img in element.imgs.imgs)
    return False


def _tls() -> ssl.SSLContext:
    """A context that verifies, using certifi's roots when present.

    Some Python builds (the python.org macOS one) ship with no trust
    store wired up, and the scratch versions of this probe needed
    SSL_CERT_FILE exported by hand to work on them.
    """
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


async def _fetch(host: str, url: str, timeout: float) -> Fetched:
    from tornado.httpclient import AsyncHTTPClient, HTTPRequest

    absolute = url if "://" in url else f"https://{host}{url}"
    response = await AsyncHTTPClient().fetch(
        HTTPRequest(absolute, headers={"User-Agent": USER_AGENT},
                    ssl_options=_tls(), request_timeout=timeout),
        raise_error=False)
    body = response.body or b""
    return Fetched(url, response.code, len(body),
                   hashlib.sha256(body).hexdigest())


async def render(host: str, query: str, timeout: float = 90.0,
                 media: bool = False) -> "tuple[Rendered, List[Fetched]]":
    """Run one page on the live site and return what it sent."""
    from tornado.httpclient import HTTPRequest
    from tornado.websocket import websocket_connect

    rendered = Rendered(query)
    fetched: List[Fetched] = []
    connection = await websocket_connect(
        HTTPRequest(f"wss://{host}/_stcore/stream",
                    headers={"Origin": f"https://{host}",
                             "User-Agent": USER_AGENT},
                    ssl_options=_tls(), connect_timeout=30,
                    request_timeout=timeout),
        subprotocols=["streamlit"], max_message_size=256 * 1024 * 1024)
    try:
        ask = BackMsg()
        ask.rerun_script.query_string = query
        await connection.write_message(ask.SerializeToString(), binary=True)

        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while True:
            remaining = deadline - loop.time()
            if remaining <= 0:
                break
            try:
                raw = await asyncio.wait_for(
                    connection.read_message(), timeout=remaining)
            except asyncio.TimeoutError:
                break
            if raw is None:              # the site closed the socket
                break
            if isinstance(raw, bytes) and fold(rendered, raw):
                break

        if media:                        # while the session is still open
            for url in dict.fromkeys(rendered.media):
                fetched.append(await _fetch(host, url, timeout))
    finally:
        connection.close()
    return rendered, fetched


def _finished_name(status: Optional[int]) -> str:
    if status is None:
        return "NEVER FINISHED (timed out or socket closed)"
    return ForwardMsg.ScriptFinishedStatus.Name(status)


async def _main(args: argparse.Namespace) -> int:
    failed = False
    served: List[Fetched] = []
    show = re.compile(args.show) if args.show else None

    landing: Optional[Rendered] = None
    if any(page_to_query(page).startswith("page=") for page in args.pages):
        try:
            landing, _ = await render(args.host, "", args.timeout)
        except Exception:                     # noqa: BLE001
            landing = None        # the per-page connect below will report it

    for page in args.pages:
        query = page_to_query(page)
        try:
            rendered, fetched = await render(
                args.host, query, args.timeout, media=args.media)
        except Exception as error:            # noqa: BLE001 -- report, go on
            print(f"--- {page} ---\n    COULD NOT CONNECT: {error!r}")
            failed = True
            continue
        served += fetched

        print(f"--- {page}  (?{query}) ---")
        print(f"    script: {_finished_name(rendered.finished)}")
        print(f"    elements: {len(rendered.texts)}   "
              f"exceptions: {len(rendered.exceptions)}   "
              f"warnings: {len(rendered.warnings)}")
        for entry in rendered.exceptions:
            print(f"    !! {entry}")
        failed |= not rendered.ok
        if fell_through(rendered, landing):
            print("    !! this is the LANDING page: the app knows no page by "
                  "that name and fell through to it")
            failed = True

        blob = "\n".join(rendered.texts)
        for needle in args.expect:
            found = needle in blob
            print(f"    {'found  ' if found else 'MISSING'} {needle!r}")
            failed |= not found

        if show:
            for line in rendered.lines():
                if show.search(line):
                    print(f"    | {line[:150]}")

        for item in fetched:
            good = item.status == 200 and item.size > 0
            print(f"    media {item.status} {item.size:>10,d} B  "
                  f"sha256 {item.sha256[:16]}…  {item.url}")
            failed |= not good

    for path in args.expect_file:
        digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        match = any(item.sha256 == digest for item in served)
        print(f"{'served ' if match else 'NOT SERVED'} byte-identical: {path}")
        failed |= not match

    print()
    print("FAILED" if failed else "every page rendered clean")
    return 1 if failed else 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Ask a running Cognisom site what a page rendered.")
    parser.add_argument("pages", nargs="+",
                        help="landing, a page name, or a raw query string")
    parser.add_argument("--host", default="cognisom.com")
    parser.add_argument("--timeout", type=float, default=90.0,
                        help="seconds to wait for each page (default 90)")
    parser.add_argument("--expect", action="append", default=[],
                        metavar="TEXT",
                        help="text every probed page must render; repeatable")
    parser.add_argument("--show", metavar="REGEX",
                        help="print rendered lines matching this, in order")
    parser.add_argument("--media", action="store_true",
                        help="GET each video/audio/image while the session "
                             "is open and report status, size and sha256")
    parser.add_argument("--expect-file", action="append", default=[],
                        metavar="PATH",
                        help="a local file the site must serve byte-identical "
                             "(implies --media); repeatable")
    args = parser.parse_args(argv)
    args.media = args.media or bool(args.expect_file)
    return asyncio.run(_main(args))


if __name__ == "__main__":
    sys.exit(main())
