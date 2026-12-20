"""Six tracks from the Erebos L0064 group infall example."""
from pathlib import Path

import numpy as np
from phalanx import Halo, Scene, System


def build():
    with np.load(Path(__file__).with_name("group.npz")) as d:
        halos = [Halo(i, p, d["z"], time=d["time"], radius=r)
                 for i, p, r in zip(d["ids"], d["pos"], d["radius"])]
    host = halos[1].hid
    scene = Scene(System(halos, 62500., length_unit="kpc/h"), origin=host, steps=6)
    scene.boundary(host, opacity=.12)
    for halo, color in zip(halos, ["orange", "white", "skyblue", "plum", "aquamarine", "salmon"]):
        scene.locator(halo.hid, size=12 if halo.hid == host else 8, color=color)
        if halo.hid != host:
            scene.trajectory(halo.hid, color=color, trail=6)
    scene.camera.fit()
    return scene


if __name__ == "__main__":
    build().render("group.mp4")
