import runpy
from pathlib import Path

import numpy as np
import pytest

from phalanx import Halo, Scene, System


def make_scene(steps=2):
    pos = np.column_stack((np.arange(5), np.arange(5)**2, np.zeros(5)))
    halo = Halo(4, pos, np.zeros(5), time=[0., 1., 3., 7., 9.], radius=.5)
    scene = Scene(System([halo], 100), start=1, stop=4, steps=steps)
    scene.trajectory(4, trail=1)
    scene.camera.fit()
    return scene


@pytest.mark.parametrize("steps", [1, 2])
def test_source_grid(tmp_path, steps):
    scene = make_scene(steps)
    frames = []
    if steps == 2:
        with pytest.warns(UserWarning, match="Interpolated") as caught:
            scene.inset(lambda ax, frame: frames.append(frame))
        assert len(caught) == 1
    else:
        scene.inset(lambda ax, frame: frames.append(frame))
    scene.export(tmp_path)
    assert [f.time for f in frames] == ([1, 2, 3, 5, 7] if steps == 2 else [1, 3, 7])
    assert frames[-1].next_snapshot == frames[-1].previous_snapshot == 3
    if steps == 2:
        f = frames[1]
        assert f.sample(np.arange(5)) == 1
        assert f.sample(np.arange(5), "nearest") == 2
        assert f.sample(np.arange(5), "linear") == 1.5
        assert f.sample(np.arange(5), lambda arr, frame: frame.time) == 2


def test_bounds_and_size():
    scene = make_scene()
    with pytest.raises(ValueError):
        scene.pause(4)
    with pytest.raises(ValueError):
        scene.locator(4, size=-1)
    scene.locator(4, size=2)
    assert np.all(scene.boundary(4).halo.radius == .5)
    assert scene.marker(4, 2, size=.1).event.snap == 2
    with pytest.raises(ValueError, match="Duplicate"):
        scene.trajectory(4)


@pytest.mark.parametrize("example", ["orbit", "group"])
def test_gallery(example):
    script = Path(__file__).parents[1] / "examples" / (example + ".py")
    scene = runpy.run_path(str(script))["build"]()
    scene.validate().require_valid(strict=True)


def test_zero_parent_and_interpolated_switch(tmp_path):
    p = np.zeros((3, 3))
    z = np.zeros(3)
    t = np.arange(3)
    host = Halo(0, p, z, time=t, radius=1.)
    child = Halo(1, p + 2, z, time=t, pid=np.array([-1, 0, -1]))
    scene = Scene(System([host, child], 100), steps=2)
    arrow, = scene.parent_arrows(1)
    assert arrow.mask.tolist() == [False, False, True, True, False]
    scene.show_redshift()
    scene.export(tmp_path)


def test_save_paraview(tmp_path, monkeypatch):
    from phalanx.viz import render_pv

    commands = []
    monkeypatch.setattr(render_pv, "require_tools", lambda *names: commands.append(names))
    monkeypatch.setattr(render_pv, "_run", lambda cmd, *args: commands.append(cmd))
    state = make_scene().save_paraview(tmp_path)
    assert state == tmp_path.resolve() / "scene.pvsm"
    assert list((tmp_path / "vtp").glob("*.pvd"))
    assert commands[0] == ("pvpython",)
    assert commands[1][-2:] == [str(tmp_path.resolve()), "--state-only"]
