"""Metric, Z-up model. Cells have stable floor/bay addresses starting at grade."""

import itertools
from dataclasses import asdict, dataclass, field, replace
from math import isfinite
from statistics import median


@dataclass
class Rules:
    strict: bool = True
    storey: tuple = (2.4, 4.5)
    window_aspect: tuple = (0.35, 2.8)
    door_aspect: tuple = (0.32, 0.70)
    door_height: tuple = (1.85, 2.6)
    leaf_mm: tuple = (30, 65)
    height_per_leaf: tuple = (32, 75)
    width_per_leaf: tuple = (14, 36)
    projection: tuple = (0.15, 0.85)  # balcony depth / storey
    adaptive: bool = False

    def validate(self):
        for key, pair in asdict(self).items():
            if key not in ("strict", "adaptive") and not (
                len(pair) == 2 and 0 < pair[0] < pair[1] < 10000
            ):
                raise ValueError(f"Invalid interval for {key}")


@dataclass
class Module:
    kind: str = "window"
    w: float = 1.5
    h: float = 1.65
    sill: float = 0.78
    leaf: float = 0.045
    balcony: float = 0
    dx: float = 0
    exception: bool = False
    panes: int = 2
    transoms: int = 0


@dataclass
class Building:
    name: str = "Terrace House"
    floors: int = 12
    bays: int = 7
    width: float = 21
    storey: float = 3
    depth: float = 12
    finish: str = "Limestone"
    module: Module = field(default_factory=Module)
    rules: Rules = field(default_factory=Rules)
    edits: dict[str, Module] = field(default_factory=dict)
    centers: list = field(default_factory=list)
    observations: dict = field(default_factory=dict)
    references: dict = field(default_factory=dict)
    balconies: int = 0
    infill: bool = False
    source_grid: tuple = ()
    corners: list = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

    @property
    def height(self):
        return self.storey * self.floors

    @property
    def pitch(self):
        return self.width / self.bays

    @property
    def matched(self):
        return tuple(self.source_grid) == (self.floors, self.bays)

    def x(self, b):
        return (
            self.width * self.centers[b]
            if self.centers and self.bays == len(self.centers)
            else (b + 0.5) * self.pitch
        )

    def at(self, f, b):
        key = address(f, b)
        if key in self.edits:
            return self.edits[key]
        if self.matched and key not in self.observations and not self.infill:
            return Module("empty")
        balcony = (
            self.module.balcony
            if f and (not self.balconies or b % self.balconies == 0)
            else 0
        )
        return replace(self.module, balcony=balcony)

    def evidence(self, f, b):
        key = address(f, b)
        if key in self.edits:
            return "Edited", None
        if self.matched:
            if key in self.observations:
                return "Observed", self.observations[key][4]
            if not self.infill:
                return "Unresolved", None
        return "Generated", None

    def cells(self):
        for f in range(self.floors):
            for b in range(self.bays):
                m = self.at(f, b)
                if m.kind != "empty":
                    yield f, b, m, self.x(b) + m.dx - m.w / 2, f * self.storey + m.sill

    def violations(self):
        self.rules.validate()
        if not (
            1 <= self.floors <= 120
            and 1 <= self.bays <= 80
            and self.floors * self.bays <= 3600
            and 0.2 <= self.width <= 1000
            and 0.3 <= self.storey <= 30
            and 0.5 <= self.depth <= 500
        ):
            raise ValueError("Check mass dimensions or reduce the grid to 3,600 cells.")
        if self.centers and (
            any(not 0 < x < 1 for x in self.centers)
            or sorted(self.centers) != self.centers
        ):
            raise ValueError("Invalid bay positions")
        issues = {}

        def check(key, label, n, limits):
            lo, hi = limits
            if not lo - 1e-8 <= n <= hi + 1e-8:
                issues.setdefault(key, []).append(
                    f"{label} {n:.3g} outside {lo:g}–{hi:g}"
                )

        check("Building", "Floor height (m)", self.storey, self.rules.storey)
        occupied = {}
        for f, b, m, x, _z in self.cells():
            key = address(f, b)
            if (
                not (1 <= m.panes <= 10 and 0 <= m.transoms <= 9)
                or m.kind not in ("window", "door")
                or not all(
                    isfinite(v) for v in (m.w, m.h, m.sill, m.leaf, m.dx, m.balcony)
                )
            ):
                raise ValueError(f"{key} · Invalid dimensions")
            margin = 0.02
            if (
                min(m.w, m.h) < 0.1
                or m.sill < 0
                or m.sill + m.h > self.storey - margin
                or x < margin
                or x + m.w > self.width - margin
                or not 0 <= m.balcony <= 10
                or (
                    m.kind == "door"
                    and (m.sill != 0 or not 0.005 <= m.leaf <= 0.18 or m.leaf >= m.w)
                )
            ):
                raise ValueError(
                    f"{key} · Opening must fit its wall and level. Check sill, offsets and thickness."
                )
            occupied.setdefault(f, []).append((x, x + m.w, key))
            if m.kind == "door":
                check(key, "Door W/H", m.w / m.h, self.rules.door_aspect)
                check(key, "Door height (m)", m.h, self.rules.door_height)
                check(key, "Leaf (mm)", m.leaf * 1000, self.rules.leaf_mm)
                check(
                    key, "Height / thickness", m.h / m.leaf, self.rules.height_per_leaf
                )
                check(key, "Width / thickness", m.w / m.leaf, self.rules.width_per_leaf)
            else:
                check(key, "Window W/H", m.w / m.h, self.rules.window_aspect)
            if m.balcony:
                check(
                    key,
                    "Projection / floor",
                    m.balcony / self.storey,
                    self.rules.projection,
                )
        for spans in occupied.values():
            spans.sort()
            for a, b in itertools.pairwise(spans):
                if b[0] - a[1] < 0.02:
                    raise ValueError(
                        f"{a[2]} and {b[2]} overlap or leave too little wall."
                    )
        return issues

    def adapt(self):
        """Fit the intersection of project priors and available wall space."""
        r = self.rules
        r.validate()
        if not r.adaptive:
            return []
        changes = []

        def adjust(obj, key, bounds):
            lo, hi = bounds
            if lo > hi:
                raise ValueError(f"No feasible {key} range for this geometry.")
            old = getattr(obj, key)
            new = max(lo, min(old, hi))
            if abs(new - old) > 1e-8:
                changes.append(f"{key} {old:.4g} → {new:.4g}")
                setattr(obj, key, new)

        if "height" not in self.references and not self.module.exception:
            adjust(self, "storey", r.storey)
        if not (1 <= self.floors <= 120 and 1 <= self.bays <= 80):
            raise ValueError("Invalid grid size")
        centers = [self.x(b) for b in range(self.bays)]
        spans = [
            min(
                centers[i] - centers[i - 1] if i else x * 2,
                centers[i + 1] - x if i + 1 < self.bays else 2 * (self.width - x),
            )
            - 0.05
            for i, x in enumerate(centers)
        ]

        def fit(v, span):
            if v.kind == "empty" or v.exception:
                return
            width_limit = span - 2 * abs(v.dx)
            if v.kind == "door":
                adjust(v, "sill", (0, 0))
                adjust(
                    v,
                    "h",
                    (r.door_height[0], min(self.storey - 0.03, r.door_height[1])),
                )
                adjust(
                    v,
                    "w",
                    (r.door_aspect[0] * v.h, min(width_limit, r.door_aspect[1] * v.h)),
                )
                adjust(
                    v,
                    "leaf",
                    (
                        max(
                            r.leaf_mm[0] / 1000,
                            v.h / r.height_per_leaf[1],
                            v.w / r.width_per_leaf[1],
                        ),
                        min(
                            r.leaf_mm[1] / 1000,
                            v.h / r.height_per_leaf[0],
                            v.w / r.width_per_leaf[0],
                        ),
                    ),
                )
            else:
                adjust(
                    v,
                    "h",
                    (0.1, min(self.storey - 0.03, width_limit / r.window_aspect[0])),
                )
                adjust(v, "sill", (0, self.storey - v.h - 0.025))
                adjust(
                    v,
                    "w",
                    (
                        max(0.1, v.h * r.window_aspect[0]),
                        min(width_limit, v.h * r.window_aspect[1]),
                    ),
                )
            if v.balcony:
                adjust(v, "balcony", tuple(x * self.storey for x in r.projection))

        fit(self.module, min(spans))
        for f in range(self.floors):
            for b in range(self.bays):
                if (key := address(f, b)) in self.edits:
                    fit(self.edits[key], spans[b])
        return changes

    def validate(self):
        issues = self.violations()
        for key, msg in issues.items():
            if self.rules.strict and not self.edits.get(key, self.module).exception:
                raise ValueError(
                    key
                    + " · "
                    + "\n".join(msg)
                    + "\nAdjust dimensions or explicitly allow an exception."
                )
        return issues

    @classmethod
    def read(cls, d):
        m = cls(
            **{
                **d,
                "module": Module(**d["module"]),
                "rules": Rules(**d["rules"]),
                "edits": {k: Module(**v) for k, v in d["edits"].items()},
            }
        )
        m.validate()
        return m


def divisions(v):
    cols = min(v.panes, max(1, int(v.w / 0.32)))
    rows = min(v.transoms + 1, max(1, int(v.h / 0.32)))
    return [v.w * i / cols for i in range(1, cols)], [
        v.h * i / rows for i in range(1, rows)
    ]


def address(f, b):
    return f"L{f + 1:02d} · {b + 1:02d}"


def demo():
    b = Building(module=Module(balcony=1.22), balconies=3)
    b.edits[address(0, 3)] = Module("door", 1.15, 2.35, 0, 0.05)
    return b


def fit_module(width, height, sill, pitch, floor, rules, constrain=True):
    """Minimize robust relative residuals among observed and regularized hypotheses."""
    w, h, s = (median(a) for a in (width, height, sill))
    if not constrain:
        return Module(w=w, h=h, sill=s)
    lo, hi = rules.window_aspect

    def cost(a, b, c):
        return sum(
            median([abs(v - t) for v in seq]) / scale
            for seq, t, scale in [
                (width, a, pitch),
                (height, b, floor),
                (sill, c, floor),
            ]
        )

    candidates = []
    for a in (w, h * lo, h * hi, pitch * 0.54):
        for b in (h, w / lo, w / hi, floor * 0.55):
            b = min(floor - 0.06, max(0.11, b))
            a = min(pitch - 0.06, max(0.11, a))
            c = max(0, min(s, floor - b - 0.04))
            penalty = max(lo - a / b, 0, a / b - hi)
            candidates.append((cost(a, b, c) + 4 * penalty, a, b, c))
    _, a, b, c = min(candidates)
    return Module(w=float(a), h=float(b), sill=float(c))
