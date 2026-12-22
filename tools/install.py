"""Create a macOS app launcher for this local checkout."""

import plistlib
import shlex
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw

root = Path(__file__).resolve().parents[1]
contents = Path.home() / "Applications/Reconstruct.app/Contents"
bin = contents / "MacOS"
resources = contents / "Resources"
bin.mkdir(parents=True, exist_ok=True)
resources.mkdir(parents=True, exist_ok=True)
launcher = bin / "Reconstruct"
launcher.write_text(
    "#!/bin/sh\ncd "
    + shlex.quote(str(root))
    + " || exit 1\n"
    + 'exec .venv/bin/python -m reconstruct.app "$@"\n'
)
launcher.chmod(0o755)
icon = Image.new("RGBA", (1024, 1024))
d = ImageDraw.Draw(icon)
d.rounded_rectangle((52, 52, 972, 972), 205, "#262b2f")
for face, color in [
    ([(239, 286), (570, 165), (570, 853), (239, 723)], "#f6f4ee"),
    ([(570, 165), (792, 278), (792, 722), (570, 853)], "#f3a75b"),
]:
    d.polygon(face, color)
for j in range(6):
    for i in range(3):
        x = 269 + i * 98

        def z(y, x=x):
            return round(317 - (x - 239) * 0.37 + y * (429 + (x - 239) * 0.75))

        d.polygon(
            [
                (x, z(j / 6)),
                (x + 63, z(j / 6) - 20 + j * 8),
                (x + 63, z((j + 0.6) / 6) - 15 + j * 8),
                (x, z((j + 0.6) / 6)),
            ],
            "#29333a",
        )
icon.save(resources / "Tower.icns")
info = {
    "CFBundleName": "Reconstruct",
    "CFBundleIdentifier": "com.ryfinance.reconstruct",
    "CFBundleVersion": "2",
    "CFBundleShortVersionString": "0.2",
    "CFBundleExecutable": "Reconstruct",
    "CFBundleIconFile": "Tower.icns",
    "CFBundlePackageType": "APPL",
    "NSHighResolutionCapable": True,
}
(contents / "Info.plist").write_bytes(plistlib.dumps(info))
subprocess.run(
    [
        "swiftc",
        "-O",
        str(root / "tools/Depth.swift"),
        "-o",
        str(root / ".venv/bin/reconstruct-depth"),
    ],
    check=True,
)
subprocess.run(
    [
        "swiftc",
        "-O",
        str(root / "tools/Recognize.swift"),
        "-o",
        str(root / ".venv/bin/reconstruct-recognize"),
    ],
    check=True,
)
subprocess.run(
    [
        "clang++",
        "-std=c++17",
        "-O3",
        "-dynamiclib",
        str(root / "tools/Raster.cpp"),
        "-o",
        str(root / ".venv/bin/reconstruct-raster-v2.dylib"),
    ],
    check=True,
)
print(contents.parent)
