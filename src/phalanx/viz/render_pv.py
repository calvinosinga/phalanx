import os
import shutil
import subprocess
import tempfile
import warnings
from pathlib import Path
import json
try:
    from . import global_names as gn
except ImportError:
    import global_names as gn
import glob
import numpy as np


FRAME_MANIFEST = "frame_manifest.json"
INSET_DIRNAME = "inset"
INSET_METADATA = "metadata.json"


def _read_json(path):
    with open(path) as handle:
        return json.load(handle)


def _load_frame_manifest(scene_dir):
    path = os.path.join(scene_dir, FRAME_MANIFEST)
    if not os.path.exists(path):
        return None
    data = _read_json(path)
    timesteps = data.get("timesteps")
    if not isinstance(timesteps, list) or not timesteps:
        raise ValueError(f"Invalid frame manifest at {path}: expected a non-empty timesteps list")
    return [float(value) for value in timesteps]


def _validate_timestep_manifest(actual, expected):
    if expected is None:
        return
    actual = np.asarray(actual, dtype=float)
    expected = np.asarray(expected, dtype=float)
    if actual.shape != expected.shape or not np.allclose(actual, expected, rtol=0.0, atol=1.0e-10):
        raise ValueError(
            "ParaView timestep union does not match the exported frame manifest: "
            f"ParaView={actual.tolist()}, manifest={expected.tolist()}"
        )


def _load_inset_metadata(scene_dir):
    path = os.path.join(scene_dir, INSET_DIRNAME, INSET_METADATA)
    if not os.path.exists(path):
        return None
    data = _read_json(path)
    required = {"frame_count", "location", "padding", "size", "timesteps"}
    missing = required.difference(data)
    if missing:
        raise ValueError(f"Invalid inset metadata at {path}: missing {sorted(missing)}")
    return data


def _frame_indices(directory):
    indices = []
    for path in glob.glob(os.path.join(directory, "frame_*.png")):
        stem = os.path.splitext(os.path.basename(path))[0]
        suffix = stem.removeprefix("frame_")
        if suffix.isdigit():
            indices.append(int(suffix))
    return sorted(indices)


def _validate_frame_sequence(directory, expected_count, label):
    expected = list(range(int(expected_count)))
    actual = _frame_indices(directory)
    if actual != expected:
        raise ValueError(
            f"{label} frame sequence in {directory} is not contiguous: "
            f"expected {expected}, found {actual}"
        )


def _overlay_position(location, padding):
    positions = {
        "upper_left": (str(padding), str(padding)),
        "upper_right": (f"W-w-{padding}", str(padding)),
        "lower_left": (str(padding), f"H-h-{padding}"),
        "lower_right": (f"W-w-{padding}", f"H-h-{padding}"),
    }
    if location not in positions:
        raise ValueError(f"Unsupported inset location {location!r}")
    return positions[location]


def _ffmpeg_command(scene_dir, fps, movie_out, inset_metadata=None):
    frames_pattern = os.path.join(scene_dir, "frames", "frame_%04d.png")
    command = ["ffmpeg", "-y", "-framerate", str(fps), "-i", frames_pattern]
    if inset_metadata is not None:
        inset_pattern = os.path.join(scene_dir, INSET_DIRNAME, "frame_%04d.png")
        command.extend(["-framerate", str(fps), "-i", inset_pattern])
        x, y = _overlay_position(inset_metadata["location"], int(inset_metadata["padding"]))
        command.extend([
            "-filter_complex",
            f"[0:v][1:v]overlay=x={x}:y={y}:format=auto[v]",
            "-map",
            "[v]",
        ])
    command.extend(["-c:v", "libx264", "-pix_fmt", "yuv420p", movie_out])
    return command


def main(scene_dir, state_path=None, verbose=1, max_size=1024, preview=False, state_only=False):
    import paraview.simple as pvs
    import xml.etree.ElementTree as ET
    import json

    ##### HELPER FUNCTIONS ##########################
    def _applyStyles(rep, styles):
        """
        Reads style dict, applies to rep
        """
        # TODO: in future, reads if the style is given as array, and creates/applies animation track.
        # 1) Color
        if gn.COLOR in styles:
            rep.DiffuseColor = styles[gn.COLOR]

        # 2) Opacity
        if gn.OPACITY in styles:
            rep.Opacity = styles[gn.OPACITY]
        
        # 3) Point size (used for point glyphs or 'Points' representation)
        if gn.SIZE in styles:
            rep.PointSize = styles[gn.SIZE]
        
        # 4) Line width & style (for line/trajectory objects)
        if gn.LWIDTH in styles:
            rep.LineWidth = styles[gn.LWIDTH]

        if gn.LSTYLE in styles:
            # ParaView expects e.g. "Solid", "Dashed", "Dotted"
            try:
                rep.LineStyle = styles[gn.LSTYLE].capitalize()
            except (AttributeError, ValueError, RuntimeError) as exc:
                if styles[gn.LSTYLE] != "solid":
                    warnings.warn(f"ParaView could not apply line style {styles[gn.LSTYLE]}: {exc}")

        # 5) Turn on/off rendering points as little spheres
        if gn.SHOW_POINTS in styles:
            rep.RenderPointsAsSpheres = bool(styles[gn.SHOW_POINTS])
        
        # 6) lighting
        if gn.LIGHTING in styles and bool(styles[gn.LIGHTING]):
            rep.Diffuse = 0.8
            rep.Specular = 0.4
            rep.SpecularPower = 25
            rep.Ambient = 0.2

        return
    
    def _is_dynamic(v, expected_width=None):
        """True if v looks like [[t, ...], ...]. Optionally enforce row length."""
        if not isinstance(v, list) or not v:
            return False
        first = v[0]
        if not isinstance(first, (list, tuple)):
            return False
        return expected_width is None or len(first) == expected_width

    def _sorted_unique_rows(rows):
        """Sort rows by time and drop duplicate times (keep last)."""
        by_t = {}
        for r in rows:
            t = float(r[0])
            by_t[t] = r  # last one wins
        return [by_t[t] for t in sorted(by_t.keys())]
    
    def _norm_keytime(snap_t, start_idx, stop_idx):
        """Map snapshot index to [0,1] normalized KeyTime for tracks."""
        s0 = float(start_idx); s1 = float(stop_idx)
        if s1 <= s0:
            return 0.0
        return (float(snap_t) - s0) / (s1 - s0)
    
    def make_animation_track(proxy, prop_name, key_rows, start_idx, stop_idx, interp_mode=None):
        """
        Create an animation track for a property on a proxy.
        key_rows: [[snap, val(s)], ...] where val(s) can be scalar or vector.
        """
        track = pvs.GetAnimationTrack(prop_name, proxy=proxy)
        keyframes = []
        for row in _sorted_unique_rows(key_rows):
            kf = pvs.CompositeKeyFrame()
            kf.KeyTime = _norm_keytime(row[0], start_idx, stop_idx)
            vals = row[1:]
            kf.KeyValues = [float(v) for v in vals]
            if interp_mode:
                kf.Interpolation = interp_mode
            keyframes.append(kf)
        track.KeyFrames = keyframes
        return track

    def _stack_bottom_right(n, right_pad=0.05, bottom_pad=0.05, dy=0.04):
        """
        Return n positions stacked from bottom-right upward (normalized coords).
        With right-justified text, we can anchor very close to 1.0.
        """
        return [[right_pad, bottom_pad + i*dy] for i in range(n)]


    def _make_scene_text_actors(view, scene_text_specs):
        """
        Returns a list of dicts with {'actor': textSource, 'series': list_or_none}
        """
        actors = []
        for spec in scene_text_specs:
            txt = spec.get("text")
            color = spec.get("color", [1,1,1])
            font = int(spec.get("font", 14))
            pos = spec.get("position", [0.05, 0.95])

            t = pvs.Text(Text=(txt if isinstance(txt, str) else ""))  # empty if dynamic
            disp = pvs.Show(t, view)
            disp.WindowLocation = "Any Location"
            disp.Position = list(pos)
            disp.Color = color
            disp.FontSize = font

            actors.append({
                "src": t,
                "series": txt if isinstance(txt, list) else None
            })
        return actors

    def _make_graphic_label_actors(
        view,
        styles,
        font_size=16,
        color_fallback=[1,1,1],
    ):
        """
        Creates stacked labels (bottom-right) for any graphic that has gn.LABEL in style.
        Returns list of dicts {'src': textSource, 'series': list_or_none}.
        """
        # Collect candidates
        items = []
        seen_labels = set()
        for name, st in styles.items():
            if name == gn.SCENE_KEY:
                continue
            if gn.LABEL in st:
                label = st[gn.LABEL]
                label_key = tuple(label) if isinstance(label, list) else label
                if label_key in seen_labels:
                    continue
                seen_labels.add(label_key)
                color = st.get(gn.COLOR, color_fallback)
                items.append((name, label, color))

        # Positions
        pos_list = _stack_bottom_right(len(items))
        actors = []
        for (name, label, color), pos in zip(items, pos_list):
            t = pvs.Text(Text=(label if isinstance(label, str) else ""))
            disp = pvs.Show(t, view)
            disp.WindowLocation = "Any Location"
            disp.Position = pos
            disp.Color = color
            disp.FontSize = int(font_size)
            actors.append({
                "src": t,
                "series": label if isinstance(label, list) else None
            })
        return actors

    ##### MAIN FUNCTION BEGINS ##########

    vtp_dir = os.path.join(scene_dir, 'vtp')
    with open(os.path.join(vtp_dir, "style.json")) as f:
        styles = json.load(f)

    
    view = pvs.GetActiveViewOrCreate('RenderView')
    pvs._DisableFirstRenderCameraReset()

    if verbose:
        print("loading graphics...")

    # load all pvd files in vtp_dir (use glob to find them)
    pvd_paths = sorted(os.path.join(vtp_dir, f"{name}.pvd") for name in styles if name != gn.SCENE_KEY)

    if not pvd_paths:
        raise FileNotFoundError(f"No PVD files found in {vtp_dir}")
    
    sources = {}
    for ppath in pvd_paths:
        # load pvd file
        tree = ET.parse(ppath)
        root = tree.getroot()
        collection = root.find('Collection')
        # there should only be one dataset in each pvd file (does this work?)
        ds = collection.findall('DataSet')
        # the groupname should match a key in the styles json
        grp = ds[0].get('group')

        if grp not in styles:
            msg = f'{grp} not found in styles json, {list(styles.keys())}'
            raise ValueError(msg)
        
        if not grp:
            raise ValueError(f"no group found for {ppath}, cannot locate styles")
        # create proxy
        reader = pvs.PVDReader(FileName = ppath)
        pvs.RenameSource(grp, reader)
        pvs.UpdatePipeline(proxy = reader)
        sources[grp] = reader


    if verbose:
        print("creating representations...")
    
    do_data_interp = False # for now, never interpolate the data since it's not currently set up for it.
    # do_interp = gn.INTERP_TYPE in scene_style

    reps = {}
    for name, src in sources.items():
        # TODO: wrap src in TimeInterplator. Requires change to graphic class to make consistent topology
        if do_data_interp:
            rep_src = pvs.TemporalInterpolator(Input = src)
        else:
            rep_src = src
        rep = pvs.Show(rep_src, view)
        
        # _applyStyles will handle both static and dynamic styles in the future
        _applyStyles(rep, styles[name])
        reps[name] = rep


    if verbose:
        print("adjusting camera and scene...")

    scene_style = styles.get(gn.SCENE_KEY, {})
    annotations = scene_style.get(gn.TEXT, [])

    text_actors = _make_scene_text_actors(view, annotations)
    grph_label_actors = _make_graphic_label_actors(
        view,
        styles,
        font_size=scene_style.get(gn.LEGEND_FONT_SIZE, 16),
    )
    start_idx = int(scene_style[gn.START])
    stop_idx = int(scene_style[gn.STOP])

    do_cam_tracks  = True   # allow dynamic camera now

    # camera interpolation type (validate only if present)
    interp_type = scene_style.get(gn.INTERP_TYPE)
    VALID_INTERP = {"Linear", "Spline", "Boolean"}
    if interp_type is not None and interp_type not in VALID_INTERP:
        raise ValueError(f"Invalid interpolation '{interp_type}'. Allowed: {sorted(VALID_INTERP)}")

    # oversampling factor (used only when do_data_interp is True)
    interp_num = int(scene_style.get(gn.INTERP_STEP, 4))
    # always static settings
    if gn.BACKGROUND_COLOR in scene_style:
        view.UseColorPaletteForBackground = 0
        bg = list(scene_style[gn.BACKGROUND_COLOR])
        if max(bg) > 1.0:  # allow 0-255 input
            bg = [c / 255.0 for c in bg]
        view.Background = bg
    
    if gn.CAM_PROJ in scene_style:
        view.CameraParallelProjection = int(bool(scene_style[gn.CAM_PROJ]))

    if gn.VIEW_SIZE in scene_style or preview:
        size = list(scene_style.get(gn.VIEW_SIZE, [1, 1]))
        smax = max(size[0], size[1])
        size[0] /= smax; size[1] /= smax
        # make sure the width and height are even numbers for ffmpeg
        width = max(2, round(size[0] * max_size))
        height = max(2, round(size[1] * max_size))
        width = width if (width % 2 == 0) else width + 1
        height = height if (height % 2 == 0) else height + 1
        view.ViewSize = [width, height]

    view.OrientationAxesVisibility = 0

    # potentially dynamic settings
    pos_spec = scene_style.get(gn.CAM_POS)    # either [x,y,z] or [[snap,x,y,z],...]
    foc_spec = scene_style.get(gn.CAM_FOC)
    up_spec  = scene_style.get(gn.CAM_UP)
    z_spec   = scene_style.get(gn.CAM_ZOOM)   # scalar or [[snap,scale],...]
    ang_spec = scene_style.get(gn.CAM_ANGLE)  # scalar or [[snap,deg],...]
    interp_type = scene_style.get(gn.INTERP_TYPE)
    # Dynamic → per-property tracks; static → set once on the view.
    if _is_dynamic(pos_spec, 4) and do_cam_tracks:
        make_animation_track(view, "CameraPosition",     pos_spec, start_idx, stop_idx, interp_type)
    elif isinstance(pos_spec, (list, tuple)) and len(pos_spec) == 3:
        view.CameraPosition = [float(pos_spec[0]), float(pos_spec[1]), float(pos_spec[2])]

    if _is_dynamic(foc_spec, 4) and do_cam_tracks:
        make_animation_track(view, "CameraFocalPoint",   foc_spec, start_idx, stop_idx, interp_type)
    elif isinstance(foc_spec, (list, tuple)) and len(foc_spec) == 3:
        view.CameraFocalPoint = [float(foc_spec[0]), float(foc_spec[1]), float(foc_spec[2])]

    if _is_dynamic(up_spec, 4) and do_cam_tracks:
        make_animation_track(view, "CameraViewUp",       up_spec,  start_idx, stop_idx, interp_type)
    elif isinstance(up_spec, (list, tuple)) and len(up_spec) == 3:
        view.CameraViewUp = [float(up_spec[0]), float(up_spec[1]), float(up_spec[2])]

    if _is_dynamic(z_spec, 2) and do_cam_tracks:
        make_animation_track(view, "CameraParallelScale", z_spec,  start_idx, stop_idx, interp_type)
    elif isinstance(z_spec, (int, float)):
        view.CameraParallelScale = float(z_spec)

    if _is_dynamic(ang_spec, 2) and do_cam_tracks:
        make_animation_track(view, "CameraViewAngle",     ang_spec, start_idx, stop_idx, interp_type)
    elif isinstance(ang_spec, (int, float)):
        view.CameraViewAngle = float(ang_spec)

    anim = pvs.GetAnimationScene()
    tk   = pvs.GetTimeKeeper()

    # Get dataset time range once
    if hasattr(tk, "TimeRange"):
        t0, t1 = float(tk.TimeRange[0]), float(tk.TimeRange[1])
    else:
        t0, t1 = 0.0, 1.0

    if do_data_interp:
        # continuous timeline with oversampling
        num_snaps  = max(1, int(round(stop_idx - start_idx)))
        num_frames = max(2, num_snaps * interp_num + 1)

        anim.PlayMode = 'Sequence'
        anim.StartTime = t0
        anim.EndTime = t1
        anim.NumberOfFrames = num_frames

        frame_times = [t0 + (t1 - t0) * (i / (num_frames - 1)) for i in range(num_frames)]
    else:
        # discrete data steps
        anim.UpdateAnimationUsingDataTimeSteps()
        times = list(getattr(tk, "TimestepValues", []))
        if not times:
            times = [t0]  # fallback if empty
        _validate_timestep_manifest(times, _load_frame_manifest(scene_dir))
        frame_times = times
        num_frames = len(frame_times)

    if state_only:
        tk.Time = anim.AnimationTime = float(frame_times[0])
        for actor in [*text_actors, *grph_label_actors]:
            if actor["series"] is not None and len(actor["series"]):
                actor["src"].Text = actor["series"][0]
        _save_state(pvs, scene_dir, state_path)
        return

    if verbose:
        print(f"rendering {num_frames} frames...")



    # Prepare frames dir
    # Publish new frames only after every screenshot succeeds. A failed
    # renderer leaves its partial output alongside the previous sequence.
    frames_dir = tempfile.mkdtemp(dir=scene_dir, prefix=".rendering-")
    if verbose:
        print(f"Writing frames to {frames_dir}", flush=True)
    for i, t in enumerate(frame_times):
        series_index = int(t) - start_idx if preview else i
        tk.Time = float(t)
        anim.AnimationTime = float(t)
        # Update scene-wide dynamic texts
        for a in text_actors:
            if a["series"] is not None:
                if series_index < len(a["series"]):
                    a["src"].Text = a["series"][series_index]

        # Update per-graphic dynamic labels
        for a in grph_label_actors:
            if a["series"] is not None:
                if series_index < len(a["series"]):
                    a["src"].Text = a["series"][series_index]
        pvs.Render(view=view)
        pvs.SaveScreenshot(os.path.join(frames_dir, f"frame_{i:04d}.png"),
                        viewOrLayout=view,
                        ImageResolution=view.ViewSize)
        
    _validate_frame_sequence(frames_dir, num_frames, "ParaView")
    dest = Path(scene_dir) / "frames"
    with tempfile.TemporaryDirectory(dir=scene_dir) as tmp:
        old = Path(tmp) / "previous"
        if dest.exists():
            dest.rename(old)
        try:
            Path(frames_dir).rename(dest)
        except OSError:
            if old.exists():
                old.rename(dest)
            raise
    if preview:
        return
    if verbose:
        print("saving state to pvsm")
    
    _save_state(pvs, scene_dir, state_path)


def _save_state(pvs, scene_dir, state_path):
    pvsm_path = state_path or os.path.join(scene_dir, "scene.pvsm")
    os.makedirs(os.path.dirname(os.path.abspath(pvsm_path)), exist_ok=True)

    # Save the state beside the durable artifacts when an explicit path is given.
    with tempfile.TemporaryDirectory(dir=os.path.dirname(os.path.abspath(pvsm_path))) as stage:
        temp_state = os.path.join(stage, "scene.pvsm")
        pvs.SaveState(temp_state)
        os.replace(temp_state, pvsm_path)

    return




class RenderError(RuntimeError):
    """A rendering or encoding step failed. Keep the inputs for recovery."""


def require_tools(*names):
    missing = [name for name in names if shutil.which(name) is None]
    if missing:
        raise RenderError(f"Missing executable(s) {', '.join(missing)}. Add them to PATH before rendering.")


def _run(command, stage, scene_dir):
    try:
        subprocess.run(command, check=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RenderError(f"{stage} failed in {scene_dir}: {exc}") from exc


def render(scene_dir, fps, cleanup_frames=True, verbose=1, movie_path=None, state_path=None, *, pauses=None):
    """Render in ParaView, then encode. Preserve frames on failure."""
    require_tools("pvpython", "ffmpeg")
    _check_fps(fps)
    scene_dir = Path(scene_dir).resolve()
    command = ["pvpython", os.path.abspath(__file__), str(scene_dir)]
    if state_path is not None:
        command.extend(["--state", str(state_path)])
    _run(command, "ParaView", scene_dir)
    return encodeMovie(scene_dir, fps, movie_path=movie_path, cleanup_frames=cleanup_frames, verbose=verbose, pauses=pauses)


def _check_fps(fps):
    if not np.isfinite(float(fps)) or float(fps) <= 0:
        raise ValueError("fps must be positive and finite")


def encodeMovie(scene_dir, fps, *, movie_path=None, cleanup_frames=False, verbose=1, pauses=None):
    """Encode existing PNGs independently of ParaView. Keep frames by default."""
    require_tools("ffmpeg")
    _check_fps(fps)
    scene_dir = Path(scene_dir)
    frames_dir = scene_dir / "frames"
    movie_out = Path(movie_path) if movie_path else scene_dir / "scene.mp4"
    movie_out.parent.mkdir(parents=True, exist_ok=True)
    manifest = _load_frame_manifest(scene_dir)
    inset_metadata = _load_inset_metadata(scene_dir)
    expected_count = len(manifest) if manifest is not None else len(_frame_indices(frames_dir))
    if not expected_count:
        raise RenderError(f"No frames to encode in {frames_dir}")
    _validate_frame_sequence(frames_dir, expected_count, "ParaView")
    if inset_metadata is not None:
        inset_count = int(inset_metadata["frame_count"])
        if inset_count != expected_count:
            raise ValueError(
                f"Inset frame count {inset_count} does not match ParaView frame count {expected_count}"
            )
        if manifest is not None:
            _validate_timestep_manifest(inset_metadata["timesteps"], manifest)
        _validate_frame_sequence(
            os.path.join(scene_dir, INSET_DIRNAME), inset_count, "inset"
        )
    with tempfile.TemporaryDirectory(dir=movie_out.parent, prefix=".encode-") as stage:
        temp_movie = Path(stage) / movie_out.name
        source = scene_dir
        if pauses:
            # Repeat links only after checking the original frame manifest.
            source = Path(stage)
            for folder in (["frames", INSET_DIRNAME] if inset_metadata else ["frames"]):
                (source / folder).mkdir()
                output_index = 0
                for index in range(expected_count):
                    frame = scene_dir / folder / f"frame_{index:04d}.png"
                    for _ in range(1 + round(fps * pauses.get(index, 0))):
                        (source / folder / f"frame_{output_index:04d}.png").symlink_to(frame.resolve())
                        output_index += 1
        command = _ffmpeg_command(source, fps, str(temp_movie), inset_metadata)
        _run(command, "FFmpeg", scene_dir)
        if not temp_movie.is_file() or not temp_movie.stat().st_size:
            raise RenderError(f"FFmpeg produced no movie for {scene_dir}")
        temp_movie.replace(movie_out)
    if verbose:
        print(f"Movie successfully created at {movie_out}")
    if cleanup_frames:
        for directory in [frames_dir, scene_dir / INSET_DIRNAME]:
            for index in range(expected_count):
                try:
                    (directory / f"frame_{index:04d}.png").unlink(missing_ok=True)
                except OSError as exc:
                    warnings.warn(f"Could not clean up frame in {directory}: {exc}")
        if frames_dir.exists() and not any(frames_dir.iterdir()):
            frames_dir.rmdir()
    return movie_out


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("scene_dir")
    parser.add_argument("state_path", nargs="?")
    parser.add_argument("--state")
    parser.add_argument("--preview", type=int)
    parser.add_argument("--state-only", action="store_true")
    args = parser.parse_args()
    main(args.scene_dir, args.state or args.state_path,
         max_size=args.preview or 1024, preview=args.preview is not None, state_only=args.state_only)
