# Gallery

## Reading a trajectory

<video controls muted playsinline width="75%" src="../gallery/orbit.mp4"></video>

Run `python examples/orbit.py`. Follow the dot through the gold marker. The half-second pause highlights a sampled position. The trailing line eventually leaves it behind.

[Download orbit](gallery/orbit.mp4)

## Do companions stay together?

<video controls muted playsinline width="75%" src="../gallery/group.mp4"></video>

Run `python examples/group.py`. The white point is the host center. Follow the spacing between the other five tracks as they cross the translucent host boundary. Apparent proximity in projection alone cannot establish binding.

[Download group infall](gallery/group.mp4)

The local example file examples/group.npz contains six tracks from Erebos L0064, snapshots 78–92. The arrays are ids, snap, pos (comoving kpc/h), radius (physical kpc/h), z and time. The box side is 62500 comoving kpc/h. Only the host boundary is drawn to scale. Redistribution of this extract and its movie is pending review.
