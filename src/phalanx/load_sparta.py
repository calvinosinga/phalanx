# functions for loading sparta data and quickly creating containers
try:
    from .containers import Halo, Peri, Ifl, System
    from . import global_names as gn
except ImportError:
    from containers import Halo, Peri, Ifl, System
    import global_names as gn
import numpy as np
from typing import List, Iterable

def _toIterable(var):
    if not isinstance(var, Iterable):
        return [var]
    return var

def makeHalo(sminterface, halo_id, default_position = 'x_spa') -> Halo:
    ogid = sminterface.getOrigID(halo_id)
    # get moria data for this halo
    halo_data = sminterface.getCat(ogid)
    pos = np.asarray(halo_data[default_position])
    if pos.ndim == 3 and pos.shape[1] == 1:
        pos = pos[:, 0, :]
    # by default, pos is in cMpc/h. convert to comoving kpc / h
    pos = pos * 1e3
    time = sminterface.s['simulation'].get('snap_t', None)
    try:
        alive = halo_data['mask_alive']
    except (KeyError, ValueError) as exc:
        raise ValueError("Include 'mask_alive' in the MORIA field list for makeHalo()") from exc
    halo = Halo(ogid, pos, sminterface.s['simulation']['snap_z'], time=time,
                alive=np.asarray(alive).reshape(-1))

    return halo

def _makePeriEvents(out) -> List[Peri]:
    peris = []
    if 'snap_hist' in out.dtype.names:
        for snap in out['snap_hist']:
            if snap >= 0:
                peri = Peri(snap)
                peri.setHost(out['host_orig_id'])
                peris.append(peri)
    else:
        if out['last_pericenter_snap'] >= 0:
            peri = Peri(out['last_pericenter_snap'])
            peri.setHost(out['host_orig_id'])
            peris.append(peri)
    return peris

def addPeri(sminterface, halos, host_id = None):
    halos = _toIterable(halos)
    for h in halos:
        out = sminterface.getRes(host_id, h.hid, result_type = 'res_oct', return_host_ids = True)
        ntcrs = out.shape[0] # number of instances of this halo as a tracer
        for i in range(ntcrs):
            peris = _makePeriEvents(out[i])
            for p in peris:
                h.addEvent(p)
    return

def addIfl(sminterface, halos, host_id = -1):
    halos = _toIterable(halos)

    for h in halos:
        out = sminterface.getRes(host_id, h.hid, result_type = 'res_tjy', return_host_ids = True)
        ntcrs = out.shape[0] # number of instances of this halo as a tracer
        for i in range(ntcrs):
            ifl = Ifl(out['first_snap'][i])
            ifl.setHost(out['host_orig_id'][i])
            h.addEvent(ifl)
    return

def addApo(sminterface, halos, host_id = -1):
    raise NotImplementedError("SPARTA apocenter loading is unavailable. Attach an Apo event at a known snapshot.")

def addTjy(sminterface, halos, host_id):
    halos = _toIterable(halos)

    for h in halos:
        out = sminterface.getRes(host_id, h.hid, result_type = 'res_tjy', return_host_ids = True)
        # should have shape (ntcr = 1, nsnaps)
        h.addField(gn.VR, out['vr'][0, :])
        h.addField(gn.VT, out['vt'][0, :])
        h.addField('dist', out['r'][0, :])
        
    return

def addPidFields(sminterface, halos : List[Halo], pid_keys : List[str]):
    halos = _toIterable(halos)

    for h in halos:
        halo_data = sminterface.getCat(h.hid)
        for key in pid_keys:
            pids = halo_data[key].copy(); pid_mask = pids > 0
            og_pids = sminterface.getOrigID(pids[pid_mask])
            pids[pid_mask] = og_pids
            h.addField(key, pids)
    return

def addHierarchy(sminterface, system : System, pid_key):
    if 'upid' in pid_key:
        print(f"found 'upid' key as input into addHierarchy {pid_key}, note that function expects pid")
    sys_ids = system.hids.copy()
    added_new_halo = False
    for sid in sys_ids:

        halo_data = sminterface.getCat(sid)
        pids = halo_data[pid_key]; pid_mask = pids > 0
        if not np.any(pid_mask): # skip if always a host
            continue
        # if ever subhalo, gather pids
        unq_pids = np.unique(sminterface.getOrigID(pids[pid_mask]))
        # mask out parent halos already in system
        in_mask = np.isin(unq_pids, system.hids)
        halos_to_add_ids = unq_pids[~in_mask]
        halos_to_add = []
        for hta in halos_to_add_ids:
            halo = makeHalo(sminterface, hta)
            halos_to_add.append(halo)
            added_new_halo = True
        if halos_to_add:
            system.addHalos(halos_to_add)
    
    if added_new_halo:
        # repeat until no new halos are added
        addHierarchy(sminterface, system, pid_key)
    
    return

          
def addCat(
    sminterface,
    halos : List[Halo],
    default_radius = 'R200m_bnd_cat',
    default_mass = 'M200m_bnd_cat',
    default_pid = 'parent_id_cat',
    default_upid = 'upid_R200m_bnd_cat',
    default_vel = 'v_spa',
    default_status = 'status_sparta',
    **other_fields
):
    for h in halos:

        # get moria data for this halo
        halo_data = sminterface.getCat(h.hid)
        h.addField(gn.RADIUS, halo_data[default_radius])
        h.addField(gn.MASS, halo_data[default_mass])
        # all parent ids need to be their original ID
        pids = halo_data[default_pid].copy(); pid_mask = pids > 0
        og_pids = sminterface.getOrigID(pids[pid_mask])
        pids[pid_mask] = og_pids
        h.addField(gn.PID, pids)

        upids = halo_data[default_upid].copy(); upid_mask = upids > 0
        og_upids = sminterface.getOrigID(upids[upid_mask])
        upids[upid_mask] = og_upids
        h.addField(gn.UPID, upids)
        h.addField(gn.STATUS, halo_data[default_status])
        h.addField(gn.VEL, halo_data[default_vel])
        for k,v in other_fields.items():
            h.addField(k, halo_data[v])

    return

# status fields
HALO_STATUS_NOT_FOUND = -2
HALO_STATUS_NONE = -1
HALO_STATUS_HOST = 10
HALO_STATUS_SUB = 20
HALO_STATUS_BECOMING_SUB = 21
HALO_STATUS_BECOMING_HOST = 22
HALO_STATUS_BECOMING_SUB_HOST = 23
HALO_STATUS_SWITCHED_HOST = 24
HALO_STATUS_GHOST_HOST = 30
HALO_STATUS_GHOST_SUB = 31
HALO_STATUS_GHOST_SWITCHING = 32

def makeStatus(sminterface, halos : List[Halo], sub_def : str, do_phantom = False):

    """Classify adjacent live snapshots using original parent IDs and SPARTA conventions."""
    for h in _toIterable(halos):
        data = sminterface.getCat(h.hid)
        names = data.dtype.names if isinstance(data, np.ndarray) else data
        status = data["status_sparta" if "status_sparta" in names else "sparta_status"].reshape(-1)
        pid = data[f"pid_{sub_def}"].reshape(-1).copy()
        positive = pid > 0
        pid[positive] = sminterface.getOrigID(pid[positive])
        live = h.alive & (status >= 0)
        host = live & (pid == -1)
        sub = live & (pid > 0)
        ghost = status >= 30
        if do_phantom:
            ghost |= data["phantom"].reshape(-1) == 1

        result = np.full(len(pid), HALO_STATUS_NOT_FOUND, dtype=int)
        result[~live] = HALO_STATUS_NONE
        result[status == HALO_STATUS_NOT_FOUND] = HALO_STATUS_NOT_FOUND
        result[host] = HALO_STATUS_HOST
        result[sub] = HALO_STATUS_SUB
        entered = sub & np.r_[False, host[:-1]]
        leaving = sub & np.r_[host[1:], False]
        changed = np.r_[False, sub[1:] & sub[:-1] & (pid[1:] != pid[:-1])]
        result[entered] = HALO_STATUS_BECOMING_SUB
        result[leaving] = HALO_STATUS_BECOMING_HOST
        result[entered & leaving] = HALO_STATUS_BECOMING_SUB_HOST
        result[changed] = HALO_STATUS_SWITCHED_HOST
        result[ghost & host] = HALO_STATUS_GHOST_HOST
        result[ghost & sub] = HALO_STATUS_GHOST_SUB
        result[ghost & changed] = HALO_STATUS_GHOST_SWITCHING
        h.addField(f"{sub_def}_status", result)
