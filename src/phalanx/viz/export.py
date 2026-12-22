import json
import warnings
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree.ElementTree import Element, SubElement, ElementTree
try:
    from .scenes import Scene
    from . import global_names as gn
except ImportError:
    from scenes import Scene
    import global_names as gn
import shutil

try:
    from .insets import render_scene_inset, write_frame_manifest
except ImportError:
    from insets import render_scene_inset, write_frame_manifest


def write_pvd(pvd_path, vtp_outputs):
    """
    Write a Paraview PVD file listing all VTPs at given timesteps.
    """
    root = Element("VTKFile", type="Collection", version="0.1", byte_order="LittleEndian")
    collection = SubElement(root, "Collection")
    for grpname, fname, ts in vtp_outputs:
        SubElement(collection, "DataSet", timestep=str(ts), file=os.path.basename(fname), group=grpname, part="0")
    tree = ElementTree(root)
    tree.write(pvd_path, encoding="utf-8", xml_declaration=True)

def export(scene: Scene, out_dir, delete_prev=True, *, strict=False):
    """Stage geometry, manifest and inset together. Restore prior files on swap failure."""
    report = scene.validate()
    report.require_valid(strict)
    for message in report.warnings:
        warnings.warn(message, stacklevel=2)
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root, prefix=".phalanx-") as tmp:
        stage = Path(tmp)
        if not delete_prev and (root / "vtp").exists():
            shutil.copytree(root / "vtp", stage / "vtp")
        _write_scene(scene, stage)
        _publish(stage, root)


def _publish(stage, root):
    backup = stage / "previous"
    backup.mkdir()
    installed = []
    try:
        for name in ("vtp", "inset", "frame_manifest.json"):
            dest = root / name
            if dest.exists():
                dest.rename(backup / name)
            if (stage / name).exists():
                (stage / name).rename(dest)
                installed.append(dest)
    except BaseException:
        for dest in reversed(installed):
            dest.rename(stage / dest.name)
        for old in backup.iterdir():
            old.rename(root / old.name)
        raise


def _write_scene(scene, root, selected=None):
    """Write a fresh export, optionally sampling only selected scene indices."""
    folder = root / "vtp"
    folder.mkdir(exist_ok=True)
    ranges = [(scene.start, scene.stop)] if selected is None else [(s, s + 1) for s in selected]
    expected = list(scene.timeline.frame_indices if selected is None else selected)
    style = {gn.SCENE_KEY: scene.getSceneProps()}
    emitted = set()
    for graphic in scene.getGraphics():
        name = graphic.getName()
        entries = []
        seen = set()
        for start, stop in ranges:
            files, times = graphic.writeVTP(str(folder), start, stop)
            for file, timestep in zip(files, times, strict=True):
                if timestep in seen or not start <= timestep < stop:
                    raise ValueError(f"Duplicate or out-of-range timestep {timestep} for {name}")
                if not Path(file).is_file():
                    raise ValueError(f"Missing geometry for {name} at {timestep}")
                seen.add(timestep)
                entries.append((name, file, timestep))
        if not entries:
            raise ValueError(f"No geometry files for {name}")
        emitted.update(seen)
        style[name] = graphic.getStyle()
        write_pvd(folder / f"{name}.pvd", entries)
    if sorted(emitted) != expected:
        raise ValueError("Exported graphic timesteps do not match the scene timeline")
    (folder / "style.json").write_text(json.dumps(style, indent=2, allow_nan=False))
    write_frame_manifest(root, expected)
    render_scene_inset(scene, root, expected)
