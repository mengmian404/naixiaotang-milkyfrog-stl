"""Rebuild one or more models, or inspect the published STLs without changing them."""

from pathlib import Path
import argparse
import json
import gc
import numpy as np
import trimesh
import milk_core
import frog_new
from milk import Family

ROOT = Path(__file__).resolve().parents[1]
MODELS = json.loads((ROOT / "src/models.json").read_text(encoding="utf8"))


def verify(file, expected):
    mesh = trimesh.load_mesh(file)
    if not (
        mesh.is_volume
        and mesh.is_watertight
        and mesh.is_winding_consistent
        and mesh.body_count == 1
        and mesh.area_faces.min() > 0
    ):
        raise ValueError(f"{file.name}: invalid mesh")
    if abs(mesh.bounds[0, 2]) > 0.0001:
        raise ValueError(f"{file.name}: base not on Z=0")
    if expected and not np.allclose(mesh.extents, expected["size"], atol=0.02):
        raise ValueError(f"{file.name}: unexpected dimensions {mesh.extents}")
    print(file.name, "OK", len(mesh.faces), "faces", np.round(mesh.extents, 2), "mm", flush=True)


def run():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("numbers", nargs="*", help="Model numbers, e.g. 01 03")
    p.add_argument("--all", action="store_true", help="Build every model")
    p.add_argument("--verify", action="store_true", help="Verify existing STL files only")
    p.add_argument("--out", type=Path, default=ROOT / "build")
    args = p.parse_args()
    keys = [i.zfill(2) for i in args.numbers]
    if args.all or (args.verify and not keys):
        keys = list(MODELS)
    if not keys or not all(i in MODELS for i in keys):
        p.error("Specify model numbers 01–20, --all or --verify")
    if args.out.resolve() == (ROOT / "STL").resolve():
        p.error("Use an output folder other than STL")
    if not args.verify:
        args.out.mkdir(parents=True, exist_ok=True)
        milk_core.ROOT = frog_new.OUT = args.out
    for key in keys:
        r = MODELS[key]
        src = ROOT / "STL" / r["file"]
        if args.verify:
            verify(src, r)
        else:
            code = r["key"]
            cls = frog_new.Milk if code.startswith("f") else Family
            cls(int(code[1:]), r["step"]).build()
            for ext in [".npz", ".stl"]:
                (args.out / (code + ext)).replace(args.out / (src.stem + ext))
            verify(args.out / src.name, None)
        gc.collect()


if __name__ == "__main__":
    run()
