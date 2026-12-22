"""Sparse ParaView previews. No movie encoder or persistent build directory needed."""
import copy
from numbers import Integral
from pathlib import Path
from tempfile import TemporaryDirectory

if __package__:
    from . import render_pv
    from .export import _write_scene
else:
    import render_pv
    from export import _write_scene


def snapshots(scene, snaps, max_size):
    from PIL import Image
    snaps = list(snaps)
    if not snaps or any(not isinstance(s, Integral) or not scene.start <= s < scene.stop for s in snaps):
        raise ValueError(f"Choose snapshots in [{scene.start}, {scene.stop})")
    if not isinstance(max_size, Integral) or max_size < 2:
        raise ValueError("max_size must be an integer of at least two pixels")
    render_pv.require_tools("pvpython")
    scene = copy.deepcopy(scene)
    if scene.camera.missing_required():
        scene.autoCam(padding_frac=0.1)
    scene.validate().require_valid()
    selected = sorted(set(map(int, snaps)))
    if scene.camera.has_dynamic_tracks():
        # ParaView normalizes keyframe times over the data time range.
        selected = sorted({scene.start, *selected, scene.stop - 1})
    images = {}
    with TemporaryDirectory(prefix="phalanx-preview-") as tmp:
        root = Path(tmp)
        _write_scene(scene, root, selected)
        render_pv._run(["pvpython", str(Path(render_pv.__file__).resolve()), tmp,
                        "--preview", str(max_size)], "ParaView preview", tmp)
        inset = scene.getInset()
        for i, snap in enumerate(selected):
            name = f"frame_{i:04d}.png"
            with Image.open(root / "frames" / name) as source:
                image = source.convert("RGB")
            if inset is not None:
                with Image.open(root / "inset" / name) as overlay:
                    scale = max(image.size) / 1024
                    overlay = overlay.convert("RGBA").resize(
                        tuple(max(1, round(d * scale)) for d in inset.size), Image.Resampling.LANCZOS
                    )
                    pad = round(inset.padding * scale)
                    x = pad if inset.location.endswith("left") else image.width - overlay.width - pad
                    y = pad if inset.location.startswith("upper") else image.height - overlay.height - pad
                    image.paste(overlay, (x, y), overlay)
            images[snap] = image
    return [images[s] for s in snaps]


def contact_sheet(scene, snaps, columns, max_size, path):
    from PIL import Image, ImageDraw
    snaps = list(snaps)
    if not isinstance(columns, Integral) or columns < 1:
        raise ValueError("columns must be a positive integer")
    images = snapshots(scene, snaps, max_size)
    columns = min(columns, len(images))
    rows = (len(images) + columns - 1) // columns
    width, height = images[0].size
    sheet = Image.new("RGB", (columns * width, rows * (height + 24)), "#15171a")
    draw = ImageDraw.Draw(sheet)
    for i, (snap, image) in enumerate(zip(snaps, images)):
        x, y = i % columns * width, i // columns * (height + 24)
        sheet.paste(image, (x, y))
        kind = "Frame" if scene._is_interpolated else "Snapshot"
        draw.text((x + 6, y + height + 5), f"{kind} {snap}", fill="white")
    if path is not None:
        sheet.save(path)
    return sheet
