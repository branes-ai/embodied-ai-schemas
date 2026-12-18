"""When an interface becomes buildable: the prevailing-node rule (#160).

The silicon IP catalog (``silicon_ip``) records the PHYs the sources show. It is
sparse, and most of a design's interfaces have no entry that states a rate on
the design's node. This module adds an assumption that fills the gap, and an
integrity rule that bounds it:

* **Assumption.** If a component for an interface is available at a date (a
  DRAM part at its rated speed, or, for an interface with no catalog part, the
  specification), then the logic processes prevailing at that date have PHYs
  for it, or will.
* **Integrity rule.** A process is prevailing at a date if its technology
  generation reached volume production no more than ``PREVAILING_WINDOW_YEARS``
  before it. Later generations count too: IP vendors port PHYs forward. An
  older one does not. USB 3.2 (2017) is not assumed on a 22 nm node, whose
  28 nm-generation base reached volume in 2011.

The assumption never confirms IP. ``check_ip_availability`` still reports
every interface the catalog does not prove as a gap; the rule only says
whether the gap is a plausible one (``PREVAILING``) or a design error
(``TOO_OLD``).
"""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field

#: How many years after a generation's volume production it still prevails.
#: Bounded by two cases: LPDDR5X (Micron mass production 2022) on TSMC N7
#: (2018) must prevail, 4 years; USB 3.2 (2017) on a 28 nm-generation node
#: (2011) must not, 6 years. LPDDR5 (2020) on TSMC N16 (2015) is 5.
PREVAILING_WINDOW_YEARS = 5


class DatedEvent(BaseModel):
    """A dated milestone with the source that states it."""

    year: int = Field(..., ge=1990, le=2100)
    month: int | None = Field(default=None, ge=1, le=12)
    source: str = Field(..., min_length=1, description="Publisher, title and URL")
    quote: str = Field(..., min_length=1, description="The exact text stating the milestone")
    notes: str = ""

    model_config = {"extra": "forbid"}

    def label(self) -> str:
        return f"{self.year}-{self.month:02d}" if self.month else str(self.year)


class NodeVerdict(str, Enum):
    """Whether a node is a plausible home for an interface, by the rule."""

    PREVAILING = "prevailing"  # the node's generation prevails at the component's date
    TOO_OLD = "too_old"  # the generation is older than the window: a design error
    NO_PRODUCTION_DATE = "no_production_date"  # the node has no volume-production date
    NO_COMPONENT = "no_component"  # no dated component or spec for the interface


def node_verdict(
    generation_year: int | None, component_year: int | None
) -> tuple[NodeVerdict, str]:
    """Apply the prevailing-node rule to a generation year and a component year."""
    if component_year is None:
        return NodeVerdict.NO_COMPONENT, "no dated component or specification for the interface"
    if generation_year is None:
        return (
            NodeVerdict.NO_PRODUCTION_DATE,
            "the node's generation has no volume-production date, so it cannot be placed in time",
        )
    age = component_year - generation_year
    if age <= PREVAILING_WINDOW_YEARS:
        return (
            NodeVerdict.PREVAILING,
            f"generation in volume {generation_year}, component {component_year}: "
            f"{max(age, 0)} years, within the {PREVAILING_WINDOW_YEARS}-year window",
        )
    return (
        NodeVerdict.TOO_OLD,
        f"generation in volume {generation_year}, component {component_year}: "
        f"{age} years, beyond the {PREVAILING_WINDOW_YEARS}-year window",
    )
