"""Two videos on one page claim to be the same simulation.

The public demo page shows a matplotlib recording and an RTX render side
by side. That juxtaposition is a claim -- that they are the same run --
and a reader can check part of it by counting the red crosses against the
kill count the page states.

Both are produced from ONE engine state by ``record_demo_run.py --usd``:
the stage is exported from the run already in memory, not re-simulated
from the same seed. These tests hold the artefacts to that claim, because
the cheapest way to break it is to regenerate one video and not the other.

The USD stage itself is not committed -- it is 27 MB and the page does not
serve it -- so what is checked here is the sidecar the exporter wrote
beside the videos, plus the videos' own headers.
"""
from __future__ import annotations

import json
import re
import struct
from pathlib import Path

import pytest

ASSETS = Path(__file__).resolve().parent.parent / "cognisom" / "dashboard" / "assets"
PLOT_VIDEO = ASSETS / "demo_run.mp4"
RTX_VIDEO = ASSETS / "rtx_demo.mp4"
FACTS = ASSETS / "demo_run.json"


@pytest.fixture(scope="module")
def facts():
    assert FACTS.exists(), f"{FACTS} is missing"
    return json.loads(FACTS.read_text())


def test_both_videos_ship():
    """`*.mp4` is gitignored; these two survive on an explicit negation.

    If that negation is ever dropped the files vanish from the image and
    the page degrades to a warning, with nothing failing anywhere else.
    """
    for path in (PLOT_VIDEO, RTX_VIDEO):
        assert path.exists(), f"{path.name} is missing from the assets"
        assert path.stat().st_size > 50_000, (
            f"{path.name} is {path.stat().st_size} bytes, which is too small "
            "to be a 10-second recording -- a failed transfer writes a "
            "plausible-looking short file")


@pytest.mark.parametrize("path", [PLOT_VIDEO, RTX_VIDEO],
                         ids=lambda p: p.name)
def test_each_video_is_really_an_mp4(path):
    """A truncated download is a file too, and `curl -f` returns 0 on one."""
    head = path.read_bytes()[:12]
    assert head[4:8] == b"ftyp", (
        f"{path.name} does not start with an MP4 box; it is "
        f"{head!r}")


def test_the_stage_the_rtx_video_came_from_counted_the_engines_kills(facts):
    """The claim a viewer can actually check, by counting crosses.

    The engine's own total, the markers drawn into the matplotlib
    recording, and the markers authored into the USD stage that was
    ray-traced must all be one number. They were three separate code
    paths and two of them used to double every T-cell kill.
    """
    engine = facts["immune_kills"]
    plotted = facts["kill_markers"]
    staged = facts.get("usd_kill_markers")

    assert staged is not None, (
        "demo_run.json has no usd_kill_markers, so the RTX video's stage "
        "was not exported from this run -- regenerate with "
        "`record_demo_run.py --usd`")
    assert plotted == engine, (
        f"the recording draws {plotted} kill markers against {engine} "
        "kills the engine counted")
    assert staged == engine, (
        f"the ray-traced stage draws {staged} kill markers against "
        f"{engine} kills the engine counted -- the two videos on the page "
        "would show different numbers of crosses")


def test_the_duplicates_were_suppressed_in_both_paths(facts):
    """Equal counts could also mean neither path deduplicated.

    Both writers must report having dropped the same duplicates, so this
    cannot pass by the doubling being absent from the run.
    """
    assert facts["duplicate_kill_markers_dropped"] > 0, (
        "no duplicate kill markers were dropped in this run, so the "
        "agreement above does not demonstrate deduplication -- pick a run "
        "with T-cell kills in it")
    assert (facts["usd_duplicate_kills_suppressed"]
            == facts["duplicate_kill_markers_dropped"]), (
        f"the recording dropped {facts['duplicate_kill_markers_dropped']} "
        f"duplicates and the stage dropped "
        f"{facts['usd_duplicate_kills_suppressed']} -- they are supposed to "
        "be the same events from the same run")


def test_the_run_was_scored_by_the_real_predictor(facts):
    """The PWM fallback is a different biology, not a rounding difference.

    Measured 2026-11-06 on this exact configuration: the fallback gave
    115 kills and a cancer population ending at 65, against 98 and 79
    under MHCflurry. A page that says "real patient callset" must not be
    illustrated by the approximation.
    """
    assert facts["predictor"] == "mhcflurry", (
        f"the shipped recording was scored by {facts['predictor']!r}. "
        "Re-record with $HOME/.venvs/mhcflurry/bin/python (3.11); ./venv "
        "is 3.13 and falls back to the PWM scorer silently")


def test_the_page_shows_both_and_says_which_is_which():
    """A render beside a result invites the reader to believe the beauty
    IS the result. The page has to name each one."""
    page = (Path(__file__).resolve().parent.parent / "cognisom" / "dashboard"
            / "_pages" / "43_public_demo.py").read_text()

    assert "_RTX_VIDEO" in page, "the page does not reference the RTX video"
    assert page.count("st.video(") >= 2, "the page does not show both videos"
    assert "What the model computes" in page, (
        "the recording is not labelled as the computed result")
    assert "ray-traced" in page, "the render is not labelled as a render"


# ── no page may type the recording's length by hand ──────────────────
#
# FOUND 2026-11-13, live on cognisom.com. The demo was re-recorded as a
# simulated WEEK on 2026-11-12, and the demo page was taught to read its
# duration from the sidecar. The landing page and the roadmap page were
# not: both went on saying "Twenty-four simulated hours" under a video
# of 168 of them, and nothing failed, because a wrong duration under a
# video still looks like a video.
#
# The sentence now comes from demo_provenance.duration_caption(), and
# these tests stop it being typed back in.

from cognisom.dashboard.demo_provenance import (          # noqa: E402
    duration_caption, load_facts,
)

PAGES = Path(__file__).resolve().parent.parent / "cognisom" / "dashboard"
_SURFACES = {
    "app.py (landing)": PAGES / "app.py",
    "roadmap": PAGES / "_pages" / "44_roadmap.py",
    "demo": PAGES / "_pages" / "43_public_demo.py",
}


def test_the_caption_describes_the_recording_that_shipped():
    assert duration_caption(load_facts(ASSETS)) == "A simulated week", (
        "the shipped recording is no longer a simulated week. That is "
        "fine -- but re-measure what it IS and update this, rather than "
        "widening the assertion")


def _displayed_strings(source: str) -> str:
    """Every string literal in a page's SOURCE, lowercased and joined.

    STRING LITERALS, not the file's text: a comment explaining why the
    duration must not be typed in necessarily quotes the wrong sentence
    it replaced, and a test that cannot tell a comment from a caption
    would forbid writing that comment down.

    Takes source rather than a path so the guard below can be exercised
    against a page that does type a duration in, without one having to
    exist in the repository.
    """
    import ast

    tree = ast.parse(source)
    return "\n".join(n.value.lower() for n in ast.walk(tree)
                     if isinstance(n, ast.Constant)
                     and isinstance(n.value, str))


# ── the forbidden sentences come from the builder, not from a list ────
#
# FOUND 2026-12-02. The guard below used to look for four typed phrases:
# "twenty-four simulated hours", "24 simulated hours", "twenty-four
# hours of", and "a simulated week of a tumour". Three describe a length
# the recording has not had since 2026-11-12. The fourth catches today's
# caption in exactly ONE wording -- measured: a page saying "A simulated
# week of a tumour and its immune infiltrate" is caught, and "A
# simulated week of prostate tissue" is not, nor is "3 simulated days of
# a tumour" if the demo is next recorded at 72 h. A denylist of
# sentences goes stale the same way the sentences do.
#
# Derived instead: every caption duration_caption() can emit over a grid
# of plausible run lengths, plus the caption for the recording that is
# actually shipped, plus the English number-word form of each -- because
# the sentence that shipped stale in November was typed "Twenty-four
# simulated hours", not "24".

_HOURS_GRID = (6, 12, 24, 36, 48, 72, 96, 168, 336)
"""Plausible run lengths. The demo has been 24 h, then 72 h, now 168 h."""

_NUMBER_WORDS = {"2": "two", "3": "three", "4": "four", "6": "six",
                 "12": "twelve", "14": "fourteen", "24": "twenty-four",
                 "36": "thirty-six"}
"""Digits to English for the numbers the grid produces.

The only hand-written part of the denylist, because no code here can
derive English number words, and a hand-typed caption is prose: the one
that shipped wrong said "Twenty-four", not "24".
"""


def _forbidden_duration_strings(shipped_caption: str) -> set:
    """Every sentence a page must not contain, derived from the builder."""
    captions = {duration_caption({"duration_hours": h}) for h in _HOURS_GRID}
    captions.add(shipped_caption)
    forbidden = {c.lower() for c in captions if c}
    for caption in list(forbidden):
        head, _, rest = caption.partition(" ")
        if head in _NUMBER_WORDS:
            forbidden.add(f"{_NUMBER_WORDS[head]} {rest}")
    return forbidden


def test_the_derived_denylist_holds_what_shipped_and_what_shipped_stale():
    """A guard with nothing in its needle list is the defect it guards.

    So the derivation is checked before it is trusted: it has to contain
    the caption the page displays today, the sentence that went stale on
    cognisom.com in November, and a length the demo has not had yet.
    """
    forbidden = _forbidden_duration_strings(duration_caption(load_facts(ASSETS)))

    assert "a simulated week" in forbidden          # what the page shows today
    assert "twenty-four simulated hours" in forbidden   # stale in November
    assert "24 simulated hours" in forbidden
    assert "3 simulated days" in forbidden          # the 72 h recording

    # 17 strings from the 9 grid captions and the 8 number words, measured
    # 2026-12-02. A property of the two constants above and not of the
    # recording, so re-recording the demo cannot move it.
    assert len(_forbidden_duration_strings("")) == 17, sorted(forbidden)

    # And an off-grid caption still gets in, which is what the shipped
    # one is for: at 60 h the builder says "2.5 simulated days", a
    # sentence no grid entry produces.
    assert "2.5 simulated days" in _forbidden_duration_strings(
        duration_caption({"duration_hours": 60}))


@pytest.mark.parametrize("name,path", sorted(_SURFACES.items()))
def test_no_public_surface_hard_codes_a_simulated_duration(name, path):
    text = _displayed_strings(path.read_text())
    hits = sorted(p for p in
                  _forbidden_duration_strings(duration_caption(load_facts(ASSETS)))
                  if p in text)

    assert hits == [], (
        f"{name} states the recording's length in a string: {hits}. Read "
        "it from demo_provenance.duration_caption(facts) instead -- a "
        "typed duration goes stale the next time the demo is "
        "re-recorded, and nothing will fail")


def test_the_old_denylist_missed_a_page_that_types_todays_caption():
    """The regression, demonstrated: same defect, wording it never knew."""
    def old_rule(text):
        return [p for p in ("twenty-four simulated hours",
                            "24 simulated hours", "twenty-four hours of",
                            "a simulated week of a tumour") if p in text]

    hand_typed = ('st.caption("A simulated week of prostate tissue, '
                  'computed cell by cell from a real patient callset.")')
    text = _displayed_strings(hand_typed)
    forbidden = _forbidden_duration_strings(duration_caption(load_facts(ASSETS)))

    assert old_rule(text) == []                  # ... and the guard passed
    assert [p for p in forbidden if p in text] == ["a simulated week"]


def test_the_derived_denylist_catches_a_length_the_demo_does_not_have_yet():
    """It must not be a list of today's caption either.

    A page typed against a 72 h recording is just as stale as one typed
    against a 24 h recording; both are caught without re-recording
    anything.
    """
    forbidden = _forbidden_duration_strings(duration_caption(load_facts(ASSETS)))
    for typed in ("st.caption('3 simulated days of a tumour')",
                  "st.caption('Twenty-four simulated hours of a tumour')",
                  "st.markdown('**14 simulated days**, cell by cell')"):
        text = _displayed_strings(typed)
        assert [p for p in forbidden if p in text] != [], typed


# ── and only one module may turn an hour count into words ────────────

_DURATION_IN_WORDS = re.compile(r"simulated (?:hour|day|week)")


def test_only_demo_provenance_turns_the_duration_into_words():
    """PINNED AT ONE OFFENDER, so the second cannot arrive unnoticed.

    Not a spelling check: the shape forbidden here is a page composing
    the sentence itself, whatever number it puts in it. The landing page
    and the roadmap call duration_caption(). The demo page does not --
    it reads duration_hours from the sidecar and formats its own span
    with its own 48 h threshold, so measured 2026-12-02 against the
    shipped 168 h sidecar it says "7 simulated days" where the other two
    pages say "A simulated week": one video, two public wordings.

    That is a one-line fix in _pages/43_public_demo.py, which this
    change does not own. When it lands, this set becomes empty -- and
    this test will say so by failing.
    """
    rolled_own = {name for name, path in _SURFACES.items()
                  if _DURATION_IN_WORDS.search(_displayed_strings(path.read_text()))}

    assert rolled_own == {"demo"}, (
        f"{sorted(rolled_own)} compose a simulated-duration sentence "
        "themselves. Only demo_provenance.duration_caption() may: a "
        "second renderer is a second wording of the same video, and if "
        "the demo page has been fixed, pin this to set() instead")


@pytest.mark.parametrize("hours,expected", [
    (24.0, "24 simulated hours"),
    (6.0, "6 simulated hours"),
    (168.0, "A simulated week"),
    (72.0, "3 simulated days"),
    (96.0, "4 simulated days"),
    (60.0, "2.5 simulated days"),
])
def test_a_run_of_any_length_describes_itself(hours, expected):
    assert duration_caption({"duration_hours": hours}) == expected


@pytest.mark.parametrize("facts", [None, {}, {"duration_hours": None},
                                   {"duration_hours": "soon"},
                                   {"duration_hours": 0}])
def test_a_missing_duration_makes_no_claim_at_all(facts):
    """Better a caption with no length than a caption with a wrong one."""
    assert duration_caption(facts) == ""
