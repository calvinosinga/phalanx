import json
import os
from collections import Counter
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

def export(scene : Scene, out_dir, delete_prev = True):
    vtp_dir = out_dir+'/vtp/'
    # 1. Create output directory if it doesn't exist. If it does, delete any previously exported vtp files
    if os.path.exists(vtp_dir) and delete_prev:
        shutil.rmtree(vtp_dir)
    os.makedirs(vtp_dir, exist_ok=True)
    

    graphics = scene.getGraphics()

    # 2. Check for repeated graphic names
    names = [gph.getName() for gph in graphics]
    name_counts = Counter(names)
    repeats = [n for n, count in name_counts.items() if count > 1]
    if repeats:
        raise ValueError(f"Duplicate graphic names found: {repeats}")

    # 3. Write VTP and PVD files and collect outputs
    style = {}
    all_timesteps = set()

    for gph in graphics:
        vtp_outputs = []  # List of tuples: (grpname, fname, timestep)
        fnames, tsteps = gph.writeVTP(vtp_dir, scene.start, scene.stop)
        all_timesteps.update(float(ts) for ts in tsteps)
        name = gph.getName()
        for fn, ts in zip(fnames, tsteps):
            vtp_outputs.append((name, fn, ts))
        style[name] = gph.getStyle()
        pvd_path = os.path.join(vtp_dir, f'{name}.pvd')
        write_pvd(pvd_path, vtp_outputs)
        
    # also add scene settings to style json
    style[gn.SCENE_KEY] = scene.getSceneProps()
    
    # 4. Save style dictionary as JSON
    style_path = os.path.join(vtp_dir, 'style.json')
    with open(style_path, 'w') as f:
        json.dump(style, f, indent=2)

    frame_timesteps = sorted(all_timesteps)
    if not frame_timesteps:
        raise ValueError("Scene export produced no timesteps; add at least one graphic before exporting")
    expected_timesteps = [float(value) for value in scene.timeline.frame_indices]
    if frame_timesteps != expected_timesteps:
        raise ValueError(
            "exported graphic timesteps do not match the scene timeline: "
            f"{frame_timesteps} != {expected_timesteps}"
        )
    write_frame_manifest(out_dir, expected_timesteps)
    render_scene_inset(scene, out_dir, expected_timesteps)

    return
