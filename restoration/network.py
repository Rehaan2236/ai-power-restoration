"""Simulated radial distribution network: segments, loads and restoration resources.

Everything here is synthetic. The network is a small two-feeder radial system
built for demonstration, not a model of any real utility network.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

# ---------------------------------------------------------------------------
# Topology. Each segment is a line section with a sectionalising switch at its
# upstream end. parent=None means the segment is fed directly by the substation.
# ---------------------------------------------------------------------------
SEGMENT_PARENT: dict[str, str | None] = {
    "S1-1": None, "S1-2": "S1-1", "S1-3": "S1-2", "S1-4": "S1-3",
    "S2-1": None, "S2-2": "S2-1", "S2-3": "S2-2",
}
SEGMENTS = list(SEGMENT_PARENT)
FEEDER_OF = {s: ("F1" if s.startswith("S1") else "F2") for s in SEGMENTS}

# Priority weights per kW (rule-based, set by the utility; values are assumptions).
CATEGORY_WEIGHT = {"Hospital": 100, "Emergency services": 80, "Industrial": 20, "Residential": 5}
# Hard ordering rule used when sequencing: lower rank is always switched in first.
CATEGORY_RANK = {"Hospital": 1, "Emergency services": 2, "Industrial": 3, "Residential": 4}
CRITICAL = {"Hospital", "Emergency services"}


@dataclass(frozen=True)
class Load:
    id: str
    name: str
    category: str
    segment: str
    nominal_kw: float

    @property
    def weight(self) -> int:
        return CATEGORY_WEIGHT[self.category]

    @property
    def rank(self) -> int:
        return CATEGORY_RANK[self.category]


LOADS: list[Load] = [
    Load("L01", "Residential Block A", "Residential", "S1-1", 180),
    Load("L02", "City General Hospital", "Hospital", "S1-2", 260),
    Load("L03", "Residential Block B", "Residential", "S1-2", 150),
    Load("L04", "Fire and Rescue Station", "Emergency services", "S1-3", 80),
    Load("L05", "Textile Mill", "Industrial", "S1-3", 320),
    Load("L06", "Police Control Room", "Emergency services", "S1-4", 60),
    Load("L07", "Residential Block C", "Residential", "S1-4", 220),
    Load("L08", "Food Processing Plant", "Industrial", "S2-1", 280),
    Load("L09", "Residential Block D", "Residential", "S2-2", 200),
    Load("L10", "Maternity Clinic", "Hospital", "S2-3", 140),
    Load("L11", "Residential Block E", "Residential", "S2-3", 160),
]
LOAD_BY_ID = {l.id: l for l in LOADS}


@dataclass
class Resource:
    """A restoration resource.

    kind: 'generator', 'battery' or 'tie'.
    bus:  segment the resource connects to.
    For a tie switch, `other_end` is either another segment or an external
    neighbouring feeder name (always energised while the tie is available).
    """
    id: str
    name: str
    kind: str
    bus: str
    capacity_kw: float
    other_end: str | None = None
    energy_kwh: float | None = None
    soc: float | None = None  # state of charge, 0..1
    available: bool = True

    def effective_capacity(self, window_h: float) -> float:
        """Power the resource can hold for the whole restoration window."""
        if not self.available:
            return 0.0
        if self.kind == "battery":
            usable_kwh = (self.energy_kwh or 0) * (self.soc or 0)
            return min(self.capacity_kw, usable_kwh / window_h)
        return self.capacity_kw


def default_resources() -> list[Resource]:
    return [
        Resource("DG1", "Backup diesel generator", "generator", "S1-2", 350),
        Resource("BESS1", "Community battery", "battery", "S1-4", 200, energy_kwh=400, soc=0.80),
        Resource("TS1", "Tie switch to neighbour feeder F3", "tie", "S1-4", 300, other_end="F3"),
        Resource("TS2", "Tie switch F1-F2", "tie", "S1-4", 200, other_end="S2-3"),
    ]


def copy_resources(resources: list[Resource]) -> list[Resource]:
    return [replace(r) for r in resources]


# ---------------------------------------------------------------------------
# Topology helpers
# ---------------------------------------------------------------------------
def children(seg: str) -> list[str]:
    return [s for s, p in SEGMENT_PARENT.items() if p == seg]


def path_from_substation(seg: str) -> list[str]:
    path = []
    cur: str | None = seg
    while cur is not None:
        path.append(cur)
        cur = SEGMENT_PARENT[cur]
    return list(reversed(path))


def energized_segments(faults: set[str]) -> set[str]:
    """Segments still supplied by the substation once faulted sections are isolated."""
    return {s for s in SEGMENTS if not any(p in faults for p in path_from_substation(s))}


def islands(faults: set[str]) -> list[set[str]]:
    """Healthy but de-energised segments, grouped into connected islands."""
    live = energized_segments(faults)
    dead = [s for s in SEGMENTS if s not in live and s not in faults]
    groups: list[set[str]] = []
    seen: set[str] = set()
    for s in dead:
        if s in seen:
            continue
        comp, stack = set(), [s]
        while stack:
            cur = stack.pop()
            if cur in comp:
                continue
            comp.add(cur)
            nbrs = children(cur) + ([SEGMENT_PARENT[cur]] if SEGMENT_PARENT[cur] else [])
            stack.extend(n for n in nbrs if n in dead and n not in comp)
        groups.append(comp)
        seen |= comp
    return groups


def island_of(seg: str, isl: list[set[str]]) -> int | None:
    for i, g in enumerate(isl):
        if seg in g:
            return i
    return None


def resource_island(r: Resource, faults: set[str], isl: list[set[str]]) -> int | None:
    """Index of the island a resource can feed, or None if it cannot help."""
    if not r.available or r.bus in faults:
        return None
    live = energized_segments(faults)
    if r.kind in ("generator", "battery"):
        return island_of(r.bus, isl)
    # tie switch: one side must be energised, the other side in an island
    ends = [r.bus, r.other_end]
    def is_live(e):
        return e not in SEGMENT_PARENT or e in live   # external feeder counts as live
    for a, b in (ends, ends[::-1]):
        if b in SEGMENT_PARENT and is_live(a) and island_of(b, isl) is not None:
            return island_of(b, isl)
    return None


@dataclass
class NetworkState:
    faults: set[str]
    demand_kw: dict[str, float]
    resources: list[Resource]
    window_h: float = 2.0

    @property
    def energized(self) -> set[str]:
        return energized_segments(self.faults)

    @property
    def islands(self) -> list[set[str]]:
        return islands(self.faults)

    def load_status(self) -> dict[str, str]:
        """'supplied' (by substation), 'faulted segment' or 'de-energised'."""
        live = self.energized
        out = {}
        for l in LOADS:
            if l.segment in live:
                out[l.id] = "supplied"
            elif l.segment in self.faults:
                out[l.id] = "faulted segment"
            else:
                out[l.id] = "de-energised"
        return out

    def reach(self) -> dict[str, set[str]]:
        """resource id -> ids of de-energised loads it can reach through switching."""
        isl = self.islands
        res = {}
        for r in self.resources:
            i = resource_island(r, self.faults, isl)
            res[r.id] = {l.id for l in LOADS if i is not None and l.segment in isl[i]}
        return res

    def capacities(self) -> dict[str, float]:
        isl = self.islands
        return {r.id: (r.effective_capacity(self.window_h)
                       if resource_island(r, self.faults, isl) is not None else 0.0)
                for r in self.resources}
