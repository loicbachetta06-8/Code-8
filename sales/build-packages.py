"""Builds the 4 itch.io upload packages into dist/.

Run:  python3 sales/build-packages.py
SPDX-License-Identifier: CC-BY-NC-SA-4.0
Copyright (c) 2026 Loïc Bachetta
"""

import os
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIST = ROOT / "dist"

NOTICE = """Code 8 Asset Pack — (c) 2026 Loïc Bachetta
Licence commerciale incluse : usage dans un nombre illimité de vos jeux.
Redistribution/revente des fichiers seuls : interdite.
Contact : loicbachetta06@gmail.com
"""

PACKS = {
    "code8-terrain-pack-v1.zip": [
        ("assets/heightmap-101.png", "heightmap-101.png"),
        ("assets/heightmap-202.png", "heightmap-202.png"),
        ("assets/heightmap-303.png", "heightmap-303.png"),
        ("assets/heightmap-101-preview.png", "heightmap-101-preview.png"),
        ("assets/heightmap-202-preview.png", "heightmap-202-preview.png"),
        ("assets/heightmap-303-preview.png", "heightmap-303-preview.png"),
        ("assets/README.md", "README.md"),
    ],
    "code8-2d-backgrounds-v1.zip": [
        (f"assets/backgrounds/{n}", n)
        for n in sorted(os.listdir(ROOT / "assets/backgrounds"))
        if n.endswith(".png")
    ],
    "code8-textures-v1.zip": [
        (f"textures/{n}", n)
        for n in sorted(os.listdir(ROOT / "textures"))
        if n.endswith(".png")
    ] + [("textures/README.md", "README.md")],
    "code8-tool-commercial.zip": [
        ("pyproject.toml", "code8/pyproject.toml"),
        ("LICENSE-COMMERCIAL.md", "code8/LICENSE-COMMERCIAL.md"),
    ] + [
        (f"src/code8/{n}", f"code8/src/code8/{n}")
        for n in sorted(os.listdir(ROOT / "src/code8"))
        if n.endswith(".py")
    ] + [("tests", None)],
}


def add_tree(zf, src_dir, prefix):
    for path in sorted(Path(src_dir).rglob("*.py")):
        zf.write(path, f"{prefix}/{path.relative_to(src_dir)}")


def main():
    DIST.mkdir(exist_ok=True)
    for name, entries in PACKS.items():
        out = DIST / name
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
            for src, arc in entries:
                if arc is None:  # tests tree (tool pack)
                    add_tree(zf, ROOT / src, "code8/tests")
                    continue
                zf.write(ROOT / src, arc)
            zf.writestr("LISEZMOI.txt", NOTICE)
        print(f"{out.name}: {out.stat().st_size // 1024} Ko, "
              f"{len(zf.namelist()) if False else sum(1 for _ in zipfile.ZipFile(out).namelist())} fichiers")
    print(f"\nTerminé → {DIST}/  (prêt à uploader sur itch.io)")


if __name__ == "__main__":
    main()
