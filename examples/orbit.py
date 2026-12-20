"""Run from a writable directory with Phalanx installed."""
import numpy as np
from phalanx import Halo, Scene, System


def build():
    t = np.linspace(0, 6, 25)
    z = np.zeros_like(t)
    pos = np.column_stack((3 * np.cos(t), 2 * np.sin(t), .4 * np.sin(t)))
    host = Halo(0, np.zeros_like(pos), z, time=t, radius=1.)
    satellite = Halo(1, pos, z, time=t)
    scene = Scene(System([host, satellite], 100.), origin=0, steps=3)
    scene.boundary(0)
    scene.locator(1, size=.12, color="skyblue")
    scene.trajectory(1, color="skyblue", trail=10)
    scene.marker(1, 6, size=.08)
    scene.pause(6, seconds=.5)
    scene.camera.orbital_plane(1, 0)
    return scene


if __name__ == "__main__":
    scene = build()
    print(scene.validate())
    scene.render("orbit.mp4")
