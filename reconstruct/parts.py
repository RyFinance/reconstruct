"""Parametric assemblies in millimetres. Parts use stable semantic identifiers."""

import math
from dataclasses import dataclass, field

import numpy as np
import trimesh as tm

PALETTES = {
    "Oak": "#ac8156",
    "Walnut": "#805439",
    "Steel": "#7c868b",
    "Glass": "#4a7476",
    "Plastic": "#606b70",
    "Fabric": "#899aa0",
    "Stone": "#c0bdb2",
    "Plaster": "#e0d9c9",
    "Brick": "#a96049",
    "Ceramic": "#e6e5e0",
    "Paint": "#616971",
}
DEFAULTS = {
    "Chair": dict(
        width=460,
        depth=430,
        seat_height=450,
        thickness=35,
        leg_width=35,
        taper=6,
        back_height=390,
        angle=8,
        slats=4,
        back_width=425,
    ),
    "Desk": dict(
        width=1300,
        depth=650,
        height=750,
        thickness=32,
        leg_width=55,
        taper=0,
        pedestals=0,
    ),
    "Cabinet": dict(width=920, depth=500, height=1030, thickness=22, panels=2),
    "Bottle": dict(diameter=84, height=295, neck=28, shoulder=70, cap=22),
    "House": dict(
        width=9600,
        depth=10400,
        wall_height=5400,
        rise=2800,
        levels=2,
        bays=3,
        overhang=300,
        door_width=950,
        door_height=2090,
        door_leaf=45,
        porch=0,
        posts=4,
    ),
    "Interior": dict(
        width=4400,
        depth=5100,
        height=2750,
        thickness=125,
        opening_width=1660,
        opening_height=1350,
        sill=850,
    ),
    "Relief": dict(width=500, depth=90, height=500),
    "Scan": dict(scale=1),
}
COUNTS = {"slats", "levels", "panels", "bays", "pedestals", "posts"}
UNITLESS = COUNTS | {"angle", "taper", "shoulder", "scale"}
EVIDENCE = {
    "Observed": "#35866e",
    "Inferred": "#c09544",
    "Generated": "#be7242",
    "Measured": "#487aaa",
    "Unresolved": "#c84e46",
    "User-defined": "#846daa",
}


@dataclass
class Study:
    kind: str
    name: str
    params: dict
    meta: dict = field(default_factory=dict)
    colors: dict = field(default_factory=dict)
    hidden: list = field(default_factory=list)
    mode: str = "Adaptive"
    references: dict = field(default_factory=dict)
    profile: list = field(default_factory=list)
    rules: dict = field(default_factory=dict)
    materials: dict = field(default_factory=dict)
    textured: bool = False

    def calibrate(self, key, value):
        if key in UNITLESS or value <= 0:
            raise ValueError("Choose a physical dimension.")
        ratio = value / self.params[key]
        self.params = {
            k: (v if k in UNITLESS else v * ratio) for k, v in self.params.items()
        }
        if "projection_scale" in self.meta:
            self.meta["projection_scale"] /= ratio
        self.references = {key: value}

    def solve(self):
        p = self.params
        if (
            self.kind not in DEFAULTS
            or set(p) != set(DEFAULTS[self.kind])
            or self.mode not in ("Strict", "Adaptive", "Advisory")
        ):
            raise ValueError("Invalid component model")
        if any(
            not math.isfinite(v)
            or abs(v) > 1e6
            or (
                v <= 0
                and k
                not in {"angle", "taper", "pedestals", "overhang", "sill", "porch"}
            )
            for k, v in p.items()
        ):
            raise ValueError("Invalid dimensions")
        if any(p[k] != int(p[k]) or not 0 <= p[k] <= 32 for k in COUNTS & p.keys()):
            raise ValueError("Invalid repeat count")
        if not all(math.isfinite(v) and 0 < v <= 1e6 for v in self.references.values()):
            raise ValueError("Invalid reference")
        changes = []

        def limit(key, low, high, hard=False):
            v = p[key]
            if low > high:
                raise ValueError(
                    f"No feasible {key} range. Check the surrounding dimensions."
                )
            if low - 1e-6 <= v <= high + 1e-6:
                return
            new = min(high, max(low, v))
            msg = f"{key.replace('_', ' ')}  {v:.2f} → {new:.2f}"
            if (
                self.mode == "Strict"
                or (hard and self.mode == "Advisory")
                or (key in self.references and self.mode == "Adaptive")
            ):
                raise ValueError(
                    msg + " • outside limits or conflicts with calibration"
                )
            if self.mode == "Adaptive":
                p[key] = new
            changes.append(msg)

        def prior(key, low, high):
            lo, hi = self.rules.get(key, (low, high))
            if not 0 < lo <= hi < 1e6:
                raise ValueError("Invalid project prior")
            limit(key, lo, hi)

        w, d = p.get("width", 0), p.get("depth", 0)
        if self.kind in ("Chair", "Desk"):
            h = p.get("seat_height", p.get("height"))
            prior("thickness", 0.025 * h, 0.17 * h)
            prior("leg_width", 0.035 * h, 0.25 * h)
            limit("thickness", 1, h * 0.8, True)
            limit("leg_width", 1, min(w, d) * 0.21, True)
            limit("taper", 0, 80, True)
            if self.kind == "Chair":
                limit("back_width", 0.4 * w, 1.25 * w, True)
                limit("angle", -15, 42, True)
                limit("back_height", 2 * p["leg_width"] + 1, 1e6, True)
            else:
                limit("pedestals", 0, 2, True)
        elif self.kind == "Bottle":
            h = p["height"]
            prior("neck", 0.16 * p["diameter"], 0.8 * p["diameter"])
            limit("neck", 0.1, p["diameter"], True)
            limit("shoulder", 20, 90, True)
            limit("cap", 1, h * (1 - p["shoulder"] / 100) * 0.8, True)
        elif self.kind == "House":
            floor = p["wall_height"] / p["levels"]
            prior("door_height", 1850, min(2600, floor * 0.95))
            limit("door_height", 50, floor * 0.98, True)
            prior("door_width", 0.32 * p["door_height"], 0.70 * p["door_height"])
            limit("door_width", 20, w / p["bays"] * 0.96, True)
            prior(
                "door_leaf",
                max(30, p["door_height"] / 75, p["door_width"] / 36),
                min(65, p["door_height"] / 32, p["door_width"] / 14),
            )
            limit("overhang", 0, w * 0.3, True)
            if p["porch"]:
                limit("porch", 300, d * 0.7, True)
                limit("posts", 2, 12, True)
        elif self.kind in ("Interior", "Cabinet"):
            limit("thickness", 1, 0.2 * min(w, d, p["height"]), True)
            if self.kind == "Interior":
                limit("opening_width", 10, w - 2 * p["thickness"], True)
                limit("sill", 0, p["height"] * 0.8, True)
                limit("opening_height", 10, p["height"] - p["sill"] - 10, True)
        self.references = {
            k: v
            for k, v in self.references.items()
            if math.isclose(p[k], v, abs_tol=0.001)
        }
        return changes


@dataclass
class Part:
    name: str
    mesh: tm.Trimesh
    color: str
    evidence: str
    group: str


# The fit search builds hundreds of cuboids. Reuse topology, never mutable geometry.
_UNIT_BOX = tm.creation.box()
_CORNERS = np.asarray(_UNIT_BOX.vertices) + 0.5
_TRIANGLES = np.asarray(_UNIT_BOX.faces)


def assembly(s, scan=None):
    p = s.params
    parts = []

    def add(name, mesh, color, evidence="Inferred", group=None):
        group = group or name
        if name in s.hidden:
            return
        if name in s.colors:
            evidence = "User-defined"
        parts.append(
            Part(
                name,
                mesh,
                s.colors.get(name, s.colors.get(group, color)),
                evidence,
                group,
            )
        )

    def box(name, x, y, z, a, b, c, color, ev="Inferred", group=None):
        if min(a, b, c) <= 0:
            raise ValueError(f"{name} has no volume")
        mesh = tm.Trimesh(
            vertices=_CORNERS * [a, b, c] + [x, y, z],
            faces=_TRIANGLES.copy(),
            process=False,
        )
        add(name, mesh, color, ev, group)
        return mesh

    w, d, h = p.get("width"), p.get("depth"), p.get("height")
    t = p.get("thickness")
    base = s.meta.get("color", "#b59066")
    if s.kind in ("Desk", "Chair"):
        chair = s.kind == "Chair"
        h = p["seat_height"] if chair else h
        leg = p["leg_width"]
        box("Seat" if chair else "Desktop", 0, 0, h - t, w, d, t, base, "Observed")
        for i, x in enumerate([leg * 0.35, w - 1.35 * leg]):
            if not chair and p["pedestals"] > 1 - i:
                a = 0.255 * w
                x = 0.03 * w if i == 0 else 0.97 * w - a
                box(
                    f"Pedestal {i + 1}",
                    x,
                    0.04 * d,
                    0,
                    a,
                    0.92 * d,
                    h - t,
                    base,
                    "Inferred",
                    "Pedestals",
                )
                for j in range(3):
                    z = j * (h - t) / 3
                    box(
                        f"Drawer {i + 1}.{j + 1}",
                        x,
                        0,
                        z,
                        a,
                        0.04 * d,
                        (h - t) * 0.32,
                        base,
                        "Generated",
                        "Drawers",
                    )
                    box(
                        f"Pull {i + 1}.{j + 1}",
                        x + 0.36 * a,
                        -0.018 * d,
                        z + 0.22 * (h - t),
                        0.28 * a,
                        0.018 * d,
                        0.026 * (h - t),
                        "#454548",
                        "Generated",
                        "Hardware",
                    )
                continue
            for j, y in enumerate([leg * 0.35, d - 1.35 * leg]):
                mesh = box(
                    f"Leg {1 + i + 2 * j}",
                    x,
                    y,
                    0,
                    leg,
                    leg,
                    h - t,
                    base,
                    "Inferred" if j == 0 else "Generated",
                    "Legs",
                )
                lower = mesh.vertices[:, 2] < 0.001
                center = np.array([x + leg / 2, y + leg / 2])
                mesh.vertices[lower, :2] = center + (
                    mesh.vertices[lower, :2] - center
                ) * (1 - p["taper"] / 100)
        if chair:
            a = p["back_height"]
            rail = p["back_width"]
            profile = s.meta.get("slat_profile", [])
            for i in range(int(p["slats"])):
                n = p["slats"]
                if len(profile) == n:
                    low, high, size = profile[i]
                else:
                    low = high = (i + 0.5) / n
                    size = min(leg * 0.8 / rail, 0.7 / n)
                b = rail * size
                x = w / 2 + rail * (low - 0.5) - b / 2
                piece = box(
                    f"Back slat {i + 1}",
                    x,
                    d - leg,
                    h,
                    b,
                    leg * 0.68,
                    a - leg,
                    base,
                    "Inferred",
                    "Backrest",
                )
                piece.vertices[piece.vertices[:, 2] > h + 0.01, 0] += rail * (
                    high - low
                )
                piece.vertices[:, 1] += (piece.vertices[:, 2] - h) * math.tan(
                    math.radians(p["angle"])
                )
            top = box(
                "Top rail",
                (w - rail) / 2,
                d - leg,
                h + a - leg,
                rail,
                leg,
                leg,
                base,
                "Observed",
                "Backrest",
            )
            top.vertices[:, 1] += (top.vertices[:, 2] - h) * math.tan(
                math.radians(p["angle"])
            )
    elif s.kind == "Bottle":
        r = p["diameter"] / 2
        neck = p["neck"] / 2
        z = h * p["shoulder"] / 100
        end = h - p["cap"]
        # Radius samples follow the photographed outline, with editable neck and shoulder.
        line = [[0, 0], [r * 0.86, 0]]
        u = np.arange(1, 42) / 42
        profile = (
            np.interp(u, np.linspace(0, 1, len(s.profile)), s.profile)
            if s.profile
            else np.ones_like(u)
        )
        line.extend(np.column_stack((np.clip(profile, 0.32, 1) * r, u * z)).tolist())
        line.extend(
            [[r * 0.92, z], [neck, z + 0.52 * (end - z)], [neck, end], [0, end]]
        )
        add("Vessel", tm.creation.revolve(line, sections=56), base, "Inferred")
        cap = tm.creation.cylinder(neck * 1.07, p["cap"], sections=56)
        cap.apply_translation([0, 0, end + p["cap"] / 2])
        add("Closure", cap, s.meta.get("cap_color", "#404449"), "Observed")
    elif s.kind == "Cabinet":
        box("Carcass", 0, t, 0, w, d - t, h, base)
        for i in range(int(p["panels"])):
            a = w / p["panels"]
            box(
                f"Panel {i + 1}",
                a * i,
                0,
                0,
                a * 0.985,
                t,
                h,
                base,
                "Inferred",
                "Doors",
            )
            box(
                f"Pull {i + 1}",
                a * (i + 0.8),
                -t,
                h * 0.43,
                a * 0.06,
                t,
                h * 0.14,
                "#44474a",
                "Generated",
                "Hardware",
            )
    elif s.kind == "House":
        z, r, e = p["wall_height"], p["rise"], p["overhang"]
        box("Walls", 0, 0, 0, w, d, z, base, "Inferred")
        a, b = w + 2 * e, d + 2 * e
        vertices = [
            [x, y, v]
            for y in [-e, b - e]
            for x, v in [(-e, z), (a - e, z), (w / 2, z + r)]
        ]
        faces = [
            [0, 1, 2],
            [3, 5, 4],
            [0, 3, 4],
            [0, 4, 1],
            [1, 4, 5],
            [1, 5, 2],
            [2, 5, 3],
            [2, 3, 0],
        ]
        roof = tm.Trimesh(vertices, faces, process=False)
        if roof.volume < 0:
            roof.invert()
        add("Gable", roof, s.meta.get("roof_color", "#665c54"), "Inferred")
        bw = w / p["bays"]
        fh = z / p["levels"]
        if p["porch"]:
            projection = p["porch"]
            margin = 0.13 * w
            height = fh * 0.93
            slab = 0.045 * fh
            size = min(0.026 * w, 0.22 * projection)
            box(
                "Porch deck",
                -margin,
                -projection,
                -slab,
                w + 2 * margin,
                projection,
                slab,
                "#80786a",
                "Inferred",
                "Porch",
            )
            box(
                "Canopy",
                -margin,
                -projection,
                height,
                w + 2 * margin,
                projection,
                slab,
                "#ded7ca",
                "Inferred",
                "Porch",
            )
            for i, x in enumerate(
                np.linspace(
                    -margin + size * 0.4, w + margin - size * 1.4, int(p["posts"])
                )
            ):
                box(
                    f"Post {i + 1}",
                    x,
                    -projection + size * 0.3,
                    0,
                    size,
                    size,
                    height,
                    "#e9e2d5",
                    "Generated",
                    "Porch",
                )
        if s.meta.get("openings") and [p["levels"], p["bays"]] == s.meta.get("layout"):
            for i, (u, v, a, b, door) in enumerate(s.meta["openings"]):
                if door:
                    x = np.clip(u * w - p["door_width"] / 2, 0, w - p["door_width"])
                    box(
                        "Entrance",
                        x,
                        -p["door_leaf"],
                        0,
                        p["door_width"],
                        p["door_leaf"],
                        p["door_height"],
                        "#714934",
                        "Inferred",
                    )
                else:
                    x = (u - a / 2) * w
                    bottom = (1 - v - b / 2) * z
                    if bottom >= z:
                        bottom = z + (bottom - z) * r / max(1, z * 0.98)
                        b = min(
                            b,
                            0.95 * (r * (1 - 2 * abs(u - 0.5) - a) - (bottom - z)) / z,
                        )
                        if b <= 0.04:
                            continue
                    offset = e if bottom >= z else 0
                    box(
                        f"Window {i + 1}",
                        x,
                        -offset - 50,
                        bottom,
                        a * w,
                        50,
                        b * z,
                        "#355363",
                        "Observed",
                        "Windows",
                    )
                    box(
                        f"Sill {i + 1}",
                        x - 0.01 * w,
                        -offset - 100,
                        bottom - 0.014 * z,
                        a * w + 0.02 * w,
                        100,
                        0.014 * z,
                        "#ece9e3",
                        "Inferred",
                        "Windows",
                    )
            return parts
        for j in range(int(p["levels"])):
            for i in range(int(p["bays"])):
                if j == 0 and i == int(p["bays"]) // 2:
                    box(
                        "Entrance",
                        bw * (i + 0.5) - p["door_width"] / 2,
                        -p["door_leaf"],
                        0,
                        p["door_width"],
                        p["door_leaf"],
                        p["door_height"],
                        "#714934",
                        "Generated",
                    )
                else:
                    a = min(0.5 * bw, 0.69 * fh)
                    x = bw * (i + 0.5) - a / 2
                    v = (j + 0.26) * fh
                    key = f"{j + 1}.{i + 1}"
                    box(
                        "Window " + key,
                        x,
                        -50,
                        v,
                        a,
                        50,
                        0.52 * fh,
                        "#355363",
                        "Generated",
                        "Windows",
                    )
                    box(
                        "Sill " + key,
                        x - 0.04 * a,
                        -100,
                        v - 0.035 * fh,
                        1.08 * a,
                        100,
                        0.035 * fh,
                        "#ece9e3",
                        "Generated",
                        "Windows",
                    )
    elif s.kind == "Interior":
        box("Floor", 0, 0, -t, w, d, t, "#ab947c", "Generated")
        for side, x in [("Left", -t), ("Right", w)]:
            box(side + " wall", x, 0, 0, t, d + t, h, base)
        a, b, z = p["opening_width"], p["opening_height"], p["sill"]
        x = (w - a) / 2
        box("Back left", 0, d, 0, x, t, h, base)
        box("Back right", w - x, d, 0, x, t, h, base)
        if z:
            box("Apron", x, d, 0, a, t, z, base)
        box("Header", x, d, z + b, a, t, h - z - b, base)
        box("Window", x, d + 0.6 * t, z, a, 0.1 * t, b, "#80a2af", "Generated")
    elif scan is not None:
        mesh = scan.copy()
        if s.kind == "Relief":
            mesh.apply_scale([w, d, h])
        else:
            mesh.apply_scale(p["scale"])
        add(
            "Surface",
            mesh,
            base,
            "Measured" if s.meta.get("metric_depth") else "Inferred",
        )
    if not parts:
        raise ValueError("No visible parts")
    return parts
