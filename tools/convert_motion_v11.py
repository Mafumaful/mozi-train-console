#!/usr/bin/env python3
"""Rebuild SuperMimic motion clips made for an older MOZI model so they load on robot_moziv1.1.xml.

Why: the clips bundled in mozi_rl (rl/tasks/supermimic/motion_reference/*/*.npz) were retargeted for a v1.0 body
tree that still had claw bodies (right/left_claw01/02). SuperMimic training on v1.1 rejects them with
"body name mismatch". The 19 joints are the same on both models, so the joint trajectories are reusable; only the
per-body targets (positions, orientations, velocities, foot sites) must be recomputed with v1.1 kinematics.

What it does, per clip:
  1. takes root pose, joint angles and contacts from the old clip (joints re-ordered by name);
  2. runs MuJoCo forward kinematics on v1.1 with the repo's own exporter (tools/retarget_core/exporter.py);
  3. shifts the root height per frame so the lowest sole is where it was in the old clip (v1.1 hips sit ~3.8 cm
     higher in the trunk, which would otherwise leave the feet in the air), then exports again;
  4. writes <motion_reference>/<name>_v11/<name>_v11.npz and a small report. The original clip is never changed.

Run from the mozi_rl repo root inside the training environment:
    python /path/to/convert_motion_v11.py                 # every clip that does not load on v1.1
    python /path/to/convert_motion_v11.py tiktok jazz_dance
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path.cwd()
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'tools'))

from retarget_core.exporter import export_supermimic_npz  # noqa: E402
from retarget_core.robot_model import load_moziv1_model  # noqa: E402

MREF = REPO / 'rl' / 'tasks' / 'supermimic' / 'motion_reference'


def names(arr):
    return [x.decode() if isinstance(x, bytes) else str(x) for x in np.asarray(arr).reshape(-1)]


def smooth(x, k=5):
    if len(x) < k:
        return x
    pad = k // 2
    xp = np.pad(x, pad, mode='edge')
    return np.convolve(xp, np.ones(k) / k, mode='valid')


def convert(name, robot, out_suffix='_v11', force=False):
    src = MREF / name / f'{name}.npz'
    dst_dir = MREF / f'{name}{out_suffix}'
    dst = dst_dir / f'{name}{out_suffix}.npz'
    if dst.exists() and not force:
        return {'clip': name, 'skipped': f'{dst} exists (use --force)'}
    with np.load(src, allow_pickle=False) as z:
        old = {k: z[k] for k in z.files}
    bodies = names(old['body_names'])
    if tuple(bodies) == tuple(robot.body_names):
        return {'clip': name, 'skipped': 'already matches v1.1'}
    jn = names(old['joint_names'])
    missing = [j for j in robot.joint_names if j not in jn]
    if missing:
        raise ValueError(f'{name}: joints missing from clip: {missing}')
    q = np.asarray(old['joint_pos'], dtype=np.float64)[:, [jn.index(j) for j in robot.joint_names]]
    fps = float(np.asarray(old['fps']).reshape(-1)[0])
    root_pos = np.asarray(old['root_pos_w'], dtype=np.float64).copy()
    root_quat = np.asarray(old['root_quat_w'], dtype=np.float64)
    contact = np.asarray(old['contact']) if 'contact' in old else np.zeros((len(q), 2), np.int8)
    try:
        meta = json.loads(str(old['metadata']))
    except (KeyError, ValueError):
        meta = {}
    meta = dict(meta, converted_from=meta.get('robot', 'unknown'), converted_by='convert_motion_v11.py',
                source_clip=f'{name}/{name}.npz')
    meta.pop('robot', None)
    meta.pop('mjcf', None)

    old_sole_z = np.asarray(old['foot_pos_w'], dtype=np.float64)[:, :, 2].min(axis=1)
    dst_dir.mkdir(parents=True, exist_ok=True)
    first = export_supermimic_npz(dst, robot, root_pos=root_pos, root_quat_wxyz=root_quat, joint_pos=q,
                                  contact=contact, fps=fps, metadata=meta)
    new_sole_z = first['foot_pos_w'][:, :, 2].astype(np.float64).min(axis=1)
    shift = smooth(old_sole_z - new_sole_z)
    root_pos[:, 2] += shift
    out = export_supermimic_npz(dst, robot, root_pos=root_pos, root_quat_wxyz=root_quat, joint_pos=q,
                                contact=contact, fps=fps,
                                metadata=dict(meta, root_z_shift_mean_m=round(float(shift.mean()), 4)))
    final_sole = out['foot_pos_w'][:, :, 2].min(axis=1)
    # carry the human-made preview along so the console / docs still have something to look at
    prev = MREF / name / f'{name}.mp4'
    if prev.is_file() and not (dst_dir / f'{name}{out_suffix}.mp4').exists():
        (dst_dir / f'{name}{out_suffix}.mp4').symlink_to(prev)
    rep = dict(clip=name, out=str(dst.relative_to(REPO)), frames=int(len(q)), fps=fps,
               removed_bodies=sorted(set(bodies) - set(robot.body_names)),
               root_z_shift_m=dict(mean=round(float(shift.mean()), 4), min=round(float(shift.min()), 4),
                                   max=round(float(shift.max()), 4)),
               sole_z_error_m=round(float(np.abs(final_sole - old_sole_z).max()), 5),
               joint_clipped_frames=int((np.abs(out['joint_pos'] - q.astype(np.float32)) > 1e-5).any(axis=1).sum()))
    (dst_dir / f'{name}{out_suffix}.convert.json').write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    return rep


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('clips', nargs='*', help='motion names (default: every clip whose bodies differ from v1.1)')
    ap.add_argument('--suffix', default='_v11')
    ap.add_argument('--force', action='store_true', help='overwrite an existing converted clip')
    a = ap.parse_args()
    robot = load_moziv1_model()
    clips = a.clips or sorted(d.name for d in MREF.iterdir()
                              if (d / f'{d.name}.npz').is_file() and not d.name.endswith(a.suffix))
    ok = True
    for c in clips:
        try:
            print(json.dumps(convert(c, robot, a.suffix, a.force), ensure_ascii=False), flush=True)
        except Exception as exc:
            ok = False
            print(json.dumps({'clip': c, 'error': f'{type(exc).__name__}: {exc}'}, ensure_ascii=False), flush=True)
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
