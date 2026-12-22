from types import SimpleNamespace

import numpy as np
import pytest

from phalanx.data import HaloCatalog, PairCatalog, EventCatalog
from phalanx.oi import Hierarchy, PericenterCatalog, PericenterDetector
from phalanx.viz import Peri


def orbit(radial=True):
    pos = np.zeros((2, 6, 3))
    pos[0, :, :2] = [[97, 0], [98.2, 0], [0, 1.6], [1.8, 0], [2.1, 0], [3, 0]]
    vel = np.zeros_like(pos)
    vel[0,1,0] = 1
    if radial:
        vel[0,2,1] = 1
    return HaloCatalog([21, 52], position=pos, velocity=vel, boxsize=100,
                       alive=np.ones((2, 6)), radius=np.ones((2, 6)),
                       vmax=np.repeat([[1], [2]], 6, axis=1))


@pytest.mark.parametrize("radial,snap", [(True, 2), (False, 5)])
def test_detection_and_viz(radial, snap):
    c = orbit(radial)
    pairs = c.find_pairs()
    assert pairs.ifl_snap.tolist() == [1]
    assert not len(c.find_pairs(radius_factor=1))
    detector = PericenterDetector()
    e = detector.detect(c, pairs, fields="all")
    assert isinstance(e, EventCatalog)
    assert e.snap.tolist() == [snap]
    assert e.lower_limit.tolist() == [not radial]
    assert e.ifl_snap.tolist() == [1]
    assert e.method[0] == ("radial" if radial else "angular")
    assert not hasattr(detector.detect(c, pairs), "method")
    result = Hierarchy.from_events(c, e)
    system = c.to_system([21,52], pericenters=e, hierarchy=result)
    halo = system.getHalo(21)
    assert halo.pid[snap] == 52
    event, = halo.getEvents()
    assert isinstance(event, Peri) and event.host_id == 52 and event.getSnap() == snap


def test_no_gap_bridging():
    c = orbit()
    c.alive[0,2] = False
    assert not len(PericenterDetector().detect(c, PairCatalog([0],[1],[1])))


def test_reorientation_preserves_inputs_and_ties():
    c = HaloCatalog([10,20], alive=np.ones((2,3)), vmax=[[1,3,2],[2,1,2]])
    e = PericenterCatalog([0], [1], [0])
    out = Hierarchy.from_events(c, e, snapshots=[0,2])
    assert out.pid.tolist() == [[20,-1],[-1,10]]
    assert e.tracer_idx.tolist() == [0]


def test_mutable_ancestry():
    c = HaloCatalog([10,20,30,40], alive=np.ones((4,4)),
                    vmax=np.repeat([[1],[2],[4],[3]], 4, axis=1))
    e = PericenterCatalog([0,1,1,0], [1,3,2,3], [0,1,2,3])
    ordered = Hierarchy.from_events(c, e, provenance=True)
    assert ordered.pid[0].tolist() == [20]*4
    assert ordered.upid[0].tolist() == [20,40,30,30]
    assert ordered.depth[0].tolist() == [1,2,2,2]
    assert ordered.assignment_event[1,3] == 2
    assert Hierarchy.from_events(c,e,prescription="first").upid[0,3] == 40
    assert Hierarchy.from_events(c,e,prescription="recent").pid[0,3] == 40


def test_import():
    result = np.array([([3,1,-1],0), ([2,-1,-1],1)],
                      dtype=[("snap_hist","i4",3),("n_is_lower_limit","i4")])
    smi = SimpleNamespace(s_tid=np.array([21,123]), s_host_oid=np.array([52,52]),
                          s={"tcr_sho":{"res_oct":result}})
    e = PericenterCatalog.from_sparta(smi, orbit(), fields="all")
    assert e.snap.tolist() == [1,3]
    assert e.select([1]).anchor_idx.tolist() == [1]


def test_repeat_requires_two_positive_samples():
    c = orbit()
    c.position[0,3:] = [99,0,0]
    c.velocity[0,3:,0] = [1,-1,-1]
    p = c.find_pairs()
    detector = PericenterDetector(max_orbits=2)
    assert detector.detect(c,p).snap.tolist() == [2,4]
    c.velocity[0,5,0] = 1
    assert detector.detect(c,p).snap.tolist() == [2]


def test_speed_gate_and_missing_entry():
    c = orbit()
    c.v200m = np.zeros_like(c.vmax)
    c.velocity[0,3:,0] = 2
    assert not len(PericenterDetector().detect(c, c.find_pairs()))
    c.alive[0,0] = False
    assert not len(c.find_pairs())
    assert c.find_pairs(include_initial=True).ifl_snap.tolist() == [1]


def test_sparta_units_and_orientation():
    m = np.zeros((3,2), dtype=[("x_mor",float,3),("v_mor",float,3),
                              ("R200m_bnd_cat",float),("mask_alive",bool),("vmax",float)])
    m["x_mor"][1,0,0] = .2
    m["R200m_bnd_cat"] = 100
    m["mask_alive"] = True
    sim = dict(snap_z=np.array([2,1,0]), Omega_m=.25, Omega_L=.75, box_size=50.)
    smi = SimpleNamespace(m=m, m_oid=[10,20], s={"simulation":sim})
    c = HaloCatalog.from_sparta(smi)
    assert c.position[0,1,0] == 200
    assert c.boxsize == 50000
    assert c.v200m[0,2] == 50
    assert c.hubble[2] == 100


def test_order_quantity_changes_parent_and_pair_orientation():
    c = HaloCatalog([10, 20, 30], alive=np.ones((3, 2)), vmax=[[1,1],[3,3],[2,2]],
                    peak=np.array([[1,1],[2,2],[3,3]], dtype=np.uint64))
    events = PericenterCatalog([0,0], [1,2], [0,1])
    assert Hierarchy.from_events(c, events).pid[0].tolist() == [20,20]
    result = Hierarchy.from_events(c, events, prescription="order", order="peak")
    assert result.pid[0].tolist() == [20,30]
    c = orbit()
    c.peak = c.vmax[::-1]
    assert c.find_pairs(order="peak").anchor_idx.tolist() == [0]
    for key in ("position", "unknown"):
        with pytest.raises(ValueError, match="scalar halo property"):
            c.find_pairs(order=key)


def test_custom_sparta_order_preserves_vmax():
    m = np.zeros((2,2), dtype=[("x_mor",float,3), ("v_mor",float,3),
                              ("R200m_bnd_cat",float), ("mask_alive",bool),
                              ("vmax",float), ("M200m_bnd_cat",float)])
    m["mask_alive"] = True
    m["vmax"] = [1,2]
    m["M200m_bnd_cat"] = [3,1]
    sim = dict(snap_z=[1,0], Omega_m=.25, Omega_L=.75, box_size=50.)
    smi = SimpleNamespace(m=m, m_oid=[10,20], s={"simulation":sim})
    c = HaloCatalog.from_sparta(smi, order="M200m_bnd_cat")
    e = PericenterCatalog([0], [1], [0])
    assert Hierarchy.from_events(c, e).pid[:,0].tolist() == [-1,10]
    assert Hierarchy.from_events(c, e, order="vmax").pid[:,0].tolist() == [20,-1]


def test_sparta_defaults_and_speed_gate():
    from phalanx.oi import SpartaDetector

    detector = SpartaDetector()
    assert detector.max_orbits == 3
    assert detector.radial_max_radius is None
    assert (detector.max_alignment, detector.tangential_alignment) == (.5, -.8)
    catalog = orbit()
    pairs = catalog.find_pairs()
    with pytest.raises(ValueError, match="v200m"):
        detector.detect(catalog, pairs)
    catalog.v200m = np.ones_like(catalog.vmax)
    catalog.velocity[0, 3, 0] = 3.
    assert detector.detect(catalog, pairs).snap[0] == 2
    catalog.velocity[0, 3, 0] = 3.01
    assert 2 not in detector.detect(catalog, pairs).snap
    assert PericenterDetector().max_orbits == 1
