"""One provenance vocabulary, for every number in the project.

Why this exists
---------------

Every quantitative module here already labels its numbers with where
they came from. That discipline is the reason this codebase can say
which of its results rest on measurements and which rest on judgement,
and it is load-bearing for every external claim the project makes.

It was, until this module, a *convention* rather than a system, and it
had already drifted.

The vocabulary was declared independently five times:

    cognisom/library/parameters.py   placeholder estimated calibrated
                                     derived measured        (ranked, enforced)
    cognisom/modules/signalling.py   measured derived estimate
                                     "model choice" placeholder  (enforced)
    cognisom/dashboard/cell_catalog  the same five, with meanings   (enforced)
    cognisom/engine/py/...           sourced derived ESTIMATE   (NOT enforced,
                                     four files, byte-identical)
    cognisom/genomics/ar_pathway_    sourced derived ESTIMATE       (enforced)
    parameters.py

``sourced`` and ``measured`` are one idea under two names, as are
``calibration-choice`` and ``model choice``; ``ESTIMATE``, ``estimated``
and ``estimate`` are three spellings of a fourth. Nothing connected
them except a dict buried in a dashboard page and two comments claiming
a vocabulary was "shared" with a file it did not import.

The drift this permitted is not hypothetical. ``calibration-choice`` has
been in live use on the kill path since the NK grading work, and the
comment documenting that file's own vocabulary still named three values,
not four. Nothing failed, because nothing checked: the engine's
``status`` was an unvalidated ``str`` on four frozen dataclasses, and the
only thing that would have caught the new word was a ``KeyError`` from
the dashboard's translation dict -- which did know about it, because
whoever added the word fixed the display and not the definition.

So: one enum, ranked once; the legacy spellings kept as aliases of it so
no stored value and no published page has to change; and validation at
construction everywhere, so the next new word fails a test instead of
quietly becoming a sixth vocabulary.

What the grades mean
--------------------

The canonical spellings are the library's, because those are persisted
in the entity store and in exported JSON. The engine's and the
dashboard's spellings are aliases and display labels respectively --
presentation of this vocabulary, not rivals to it.

This module imports nothing from ``cognisom``. Several engine modules
are deliberate import leaves, and this must not be the dependency that
ends that.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, FrozenSet, Mapping, Tuple, Union

__all__ = [
    "Provenance", "RANK", "SIMULATION_GRADE", "PUBLICATION_GRADE",
    "MEANING", "DISPLAY", "DISPLAY_ORDER", "ENGINE", "ENGINE_ORDER",
    "ALIASES",
    "coerce", "display", "meaning", "rank", "at_least", "check",
    "ProvenancedValue",
]


class Provenance(str, Enum):
    """How a value was arrived at, worst evidence to best."""

    #: No usable value yet; a default stands in. Never acceptable in a
    #: simulation -- it exists so that an uncurated number is visibly
    #: uncurated rather than indistinguishable from a measurement.
    PLACEHOLDER = "placeholder"

    #: A judgement inside a published range, or with no measurement
    #: behind its magnitude. Labelled as such in the code.
    ESTIMATED = "estimated"

    #: Fitted so that the model reproduces a stated observable. Not a
    #: measurement of the quantity itself -- nobody measures "the
    #: per-contact kill probability of a CD8 T cell", because it is an
    #: abstraction over a process -- but not a guess either, because it
    #: is constrained by something real. Must name the observable it was
    #: fitted to. Without this grade such values sit as placeholders
    #: forever, counted as missing citations no database will supply.
    CALIBRATED = "calibrated"

    #: Computed from published measurements, cited.
    DERIVED = "derived"

    #: Taken from a published measurement, cited.
    MEASURED = "measured"


#: Ascending quality. Used for comparisons and for picking the better of
#: two competing values for the same parameter.
RANK: Dict[Provenance, int] = {
    Provenance.PLACEHOLDER: 0,
    Provenance.ESTIMATED: 1,
    Provenance.CALIBRATED: 2,
    Provenance.DERIVED: 3,
    Provenance.MEASURED: 4,
}

#: Grades a simulation may legitimately consume.
SIMULATION_GRADE: FrozenSet[Provenance] = frozenset(
    {Provenance.ESTIMATED, Provenance.CALIBRATED, Provenance.DERIVED,
     Provenance.MEASURED}
)

#: The stricter bar: values defensible in a paper. A calibrated value
#: qualifies only because it is required to name the observable it was
#: fitted to, which is the thing a reviewer would ask for.
PUBLICATION_GRADE: FrozenSet[Provenance] = frozenset(
    {Provenance.CALIBRATED, Provenance.DERIVED, Provenance.MEASURED}
)

#: What each grade means, in the words the public methods page uses.
MEANING: Dict[Provenance, str] = {
    Provenance.MEASURED: "Taken from a published measurement, cited.",
    Provenance.DERIVED: "Computed from published measurements, cited.",
    Provenance.CALIBRATED:
        "A construct of the model with no biological counterpart to "
        "measure (a sensing radius, a compressed clock), or a value "
        "fitted so a mechanism reproduces a measured observable. "
        "Chosen, not sourced.",
    Provenance.ESTIMATED:
        "A judgement inside a published range, or with no measurement "
        "behind its magnitude. Labelled as such in the code.",
    Provenance.PLACEHOLDER: "No usable value yet; a default stands in.",
}

#: Reader-facing label per grade. The cell catalogue and the signalling
#: inventory have shown these words to users since they shipped, so they
#: stay as they are and this mapping is where they are now defined.
DISPLAY: Dict[Provenance, str] = {
    Provenance.MEASURED: "measured",
    Provenance.DERIVED: "derived",
    Provenance.CALIBRATED: "model choice",
    Provenance.ESTIMATED: "estimate",
    Provenance.PLACEHOLDER: "placeholder",
}

#: Display labels, most to least trustworthy.
DISPLAY_ORDER: Tuple[str, ...] = tuple(
    DISPLAY[p] for p in sorted(RANK, key=RANK.__getitem__, reverse=True)
)

#: The engine's spellings. The engine, the AR pathway and the public
#: methods page have used these words since they shipped, so they stay as
#: they are and this mapping is where they are now defined. Two spelling
#: systems is fine -- the engine's reads as code, the reader's reads as
#: English. Two independently hand-written *key sets* is the bug this
#: module exists to fix, so every page derives its keys from here.
ENGINE: Dict[Provenance, str] = {
    Provenance.MEASURED: "sourced",
    Provenance.DERIVED: "derived",
    Provenance.CALIBRATED: "calibration-choice",
    Provenance.ESTIMATED: "ESTIMATE",
    Provenance.PLACEHOLDER: "placeholder",
}

#: Engine spellings, most to least trustworthy.
ENGINE_ORDER: Tuple[str, ...] = tuple(
    ENGINE[p] for p in sorted(RANK, key=RANK.__getitem__, reverse=True)
)

#: Every spelling any module in this project has used, mapped onto the
#: grade it means. Adding a word here is a deliberate act; writing one
#: into a parameter without adding it here raises.
ALIASES: Mapping[str, Provenance] = {
    # the engine's spellings
    "sourced": Provenance.MEASURED,
    "ESTIMATE": Provenance.ESTIMATED,
    "calibration-choice": Provenance.CALIBRATED,
    # the reader-facing spellings
    "estimate": Provenance.ESTIMATED,
    "model choice": Provenance.CALIBRATED,
    # the canonical spellings, so coerce() is total over its own output
    **{p.value: p for p in Provenance},
}


def coerce(status: Union[str, Provenance]) -> Provenance:
    """Return the grade ``status`` names, whatever spelling it uses.

    Raises ``ValueError`` on a word this project has not agreed on. That
    is the point: an unrecognised status means someone has invented a
    sixth vocabulary, and the alias table above is where that decision
    gets made explicitly.
    """
    if isinstance(status, Provenance):
        return status
    try:
        return ALIASES[status]
    except (KeyError, TypeError):
        raise ValueError(
            f"unknown provenance {status!r}; the agreed words are "
            f"{sorted(ALIASES)}. If this is a new grade, add it to "
            "cognisom/provenance.py rather than beside the number."
        ) from None


def display(status: Union[str, Provenance]) -> str:
    """The reader-facing label for ``status``."""
    return DISPLAY[coerce(status)]


def meaning(status: Union[str, Provenance]) -> str:
    """What ``status`` means, for a methods page or a tooltip."""
    return MEANING[coerce(status)]


def rank(status: Union[str, Provenance]) -> int:
    """Ascending quality, for comparing two values of one parameter."""
    return RANK[coerce(status)]


def at_least(status: Union[str, Provenance],
             floor: Union[str, Provenance]) -> bool:
    """True if ``status`` is at least as well evidenced as ``floor``."""
    return rank(status) >= rank(floor)


def check(status: Union[str, Provenance], source: str, name: str) -> Provenance:
    """Validate a parameter's provenance and its citation together.

    A grade with nothing written beside it is not a grade, it is a
    label. Even an estimate has to say what it was estimated from, or
    say plainly that nothing was found -- that sentence is what a
    reviewer reads, and the AR pathway parameters have required it since
    they were written. This lifts that requirement to every parameter.
    """
    grade = coerce(status)
    if not (source or "").strip():
        raise ValueError(
            f"{name} is marked {grade.value!r} with no source text; an "
            "estimate must still say what it was estimated from, or that "
            "nothing was found"
        )
    return grade


@dataclass(frozen=True)
class ProvenancedValue:
    """A number, the range it could take, and what stands behind it.

    The engine had three of these -- ``KillParameter``,
    ``TregParameter``, ``EscapeParameter`` -- byte-identical down to the
    comment on the ``status`` field, and not one of them validated
    anything: ``status`` was a bare ``str`` on a frozen dataclass, so the
    comment naming the allowed words was decoration. That is how
    ``calibration-choice`` came into use on the kill path without the
    file that uses it listing it.

    ``low`` and ``high`` are the range the value could defensibly take,
    not a confidence interval unless the source gives one. A parameter
    whose range is a single point is saying the value is not in question,
    which is a claim, so it is worth writing deliberately.
    """

    value: float
    low: float
    high: float
    status: str
    source: str

    def __post_init__(self) -> None:
        check(self.status, self.source, type(self).__name__)
        if not (self.low <= self.value <= self.high):
            raise ValueError(
                f"{type(self).__name__} value {self.value} is outside its "
                f"own range [{self.low}, {self.high}]"
            )

    @property
    def grade(self) -> Provenance:
        """The canonical grade, whatever spelling ``status`` uses."""
        return coerce(self.status)

    def as_dict(self) -> Dict[str, object]:
        return {"value": self.value, "range": (self.low, self.high),
                "status": self.status, "source": self.source}
