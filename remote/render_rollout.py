#!/usr/bin/env python3
"""Headless rollout recorder for MOZI policies: an MP4 plus per-frame joint data that stays in step with it.

Runs inside the training environment from the mozi_rl repo root. It does not change the repo: it runs the repo's own
tools/sim2sim.py exactly as the interactive viewer would, but hands it a recording "viewer" instead of a window.
Every viewer.sync() (one per policy step) becomes one video frame and one row of joint data, so frame i of
video.mp4 and frame i of joints.json are the same simulation instant.

    python render_rollout.py --policy rl/runs/<...>/policy.json --out <dir> --steps 500 [--command 0.1 0 0]

Outputs in <dir>: video.mp4, joints.json, meta.json, and io.f32: for every frame, the exact vector the policy was fed
(input "obs") followed by every small output it returned (actions, and for SuperMimic the reference joint_pos /
joint_vel it looked up), recorded by wrapping onnxruntime.InferenceSession.run. Layout is described in joints.json["io"].
"""
import argparse
import json
import os
import runpy
import subprocess
import sys
import time
import types
from pathlib import Path

os.environ['MUJOCO_GL'] = 'egl'
# sim2sim refuses the GUI path without a display; we never open a window, the recorder replaces it.
os.environ.setdefault('DISPLAY', ':console-recorder')


def parse():
    p = argparse.ArgumentParser()
    p.add_argument('--policy', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--steps', type=int, default=500)
    p.add_argument('--command', nargs=3, type=float, default=None)
    p.add_argument('--width', type=int, default=640)
    p.add_argument('--height', type=int, default=480)
    p.add_argument('--fps', type=float, default=50.0, help='policy rate; 1 frame per policy step')
    p.add_argument('--distance', type=float, default=0.95)
    p.add_argument('--azimuth', type=float, default=135.0)
    p.add_argument('--elevation', type=float, default=-15.0)
    p.add_argument('--delay-ms', type=float, default=None)
    return p.parse_args()


def main():
    a = parse()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    repo = Path.cwd()
    sys.path.insert(0, str(repo))
    import numpy as np
    import mujoco

    state = {'rec': None, 'io': None}

    # Record what the policy actually sees and returns. Only the last call before each viewer.sync() is kept, so
    # warm-up calls at load time and any extra calls do not shift the rows against the video frames.
    import onnxruntime as ort
    _run = ort.InferenceSession.run

    def run(self, output_names, input_feed, *args, **kw):
        res = _run(self, output_names, input_feed, *args, **kw)
        try:
            names = output_names or [o.name for o in self.get_outputs()]
            obs_name = 'obs' if 'obs' in input_feed else next(iter(input_feed))
            outs = [(n, np.asarray(r)) for n, r in zip(names, res)]
            outs = [(n, r.reshape(-1)) for n, r in outs if r.size <= 64]
            extra = {k: float(np.asarray(v).reshape(-1)[0]) for k, v in input_feed.items() if k != obs_name and np.asarray(v).size == 1}
            state['io'] = (np.asarray(input_feed[obs_name], dtype=np.float32).reshape(-1), outs, extra)
        except Exception as exc:  # never let recording break the rollout
            print(f'[render] io record skipped: {exc}', flush=True)
        return res

    ort.InferenceSession.run = run

    class Recorder:
        def __init__(self, model, data, *args, **kw):
            self.model, self.data = model, data
            self.cam = mujoco.MjvCamera()
            self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            self.cam.distance, self.cam.azimuth, self.cam.elevation = a.distance, a.azimuth, a.elevation
            model.vis.global_.offwidth = max(model.vis.global_.offwidth, a.width)
            model.vis.global_.offheight = max(model.vis.global_.offheight, a.height)
            self.renderer = mujoco.Renderer(model, a.height, a.width)
            # Some replay models ship without lights or a floor texture: a brighter headlight keeps the robot visible.
            model.vis.headlight.ambient[:] = [0.45, 0.45, 0.45]
            model.vis.headlight.diffuse[:] = [0.75, 0.75, 0.75]
            model.vis.headlight.specular[:] = [0.2, 0.2, 0.2]
            self.free = model.njnt > 0 and model.jnt_type[0] == mujoco.mjtJoint.mjJNT_FREE
            J = mujoco.mjtJoint
            self.joints = [j for j in range(model.njnt) if model.jnt_type[j] in (J.mjJNT_HINGE, J.mjJNT_SLIDE)]
            self.qadr = [int(model.jnt_qposadr[j]) for j in self.joints]
            self.dadr = [int(model.jnt_dofadr[j]) for j in self.joints]
            self.frames = 0
            self.qpos, self.qvel, self.torque, self.xpos, self.root = [], [], [], [], []
            self.io_rows, self.io_layout, self.io_extra = [], None, []
            self.io_file = open(out / 'io.f32', 'wb')
            self.ff = subprocess.Popen(
                ['ffmpeg', '-nostdin', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                 '-s', f'{a.width}x{a.height}', '-r', str(a.fps), '-i', '-', '-an', '-c:v', 'libx264',
                 '-preset', 'veryfast', '-crf', '22', '-pix_fmt', 'yuv420p', '-movflags', '+faststart',
                 str(out / 'video.mp4')], stdin=subprocess.PIPE)
            state['rec'] = self

        # viewer API used by sim2sim / rl.core.viewer callers
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.close()
            return False

        def is_running(self):
            return self.frames < a.steps

        def lock(self):
            import contextlib
            return contextlib.nullcontext()

        def sync(self, *args, **kw):
            if self.frames >= a.steps:
                return
            m, d = self.model, self.data
            root = d.qpos[0:3] if self.free else d.xpos[1]
            self.cam.lookat[:] = [root[0], root[1], max(0.18, float(root[2]))]
            self.renderer.update_scene(d, camera=self.cam)
            self.ff.stdin.write(self.renderer.render().tobytes())
            self.qpos.append([round(float(d.qpos[i]), 5) for i in self.qadr])
            self.qvel.append([round(float(d.qvel[i]), 4) for i in self.dadr])
            self.torque.append([round(float(d.qfrc_actuator[i]), 4) for i in self.dadr])
            self.xpos.append([round(float(v), 4) for v in d.xpos[1:].reshape(-1)])
            if self.free:
                w, x, y, z = (float(v) for v in d.qpos[3:7])
                roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
                pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))
                yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
                self.root.append([round(float(v), 4) for v in (*d.qpos[0:3], roll, pitch, yaw)])
            io = state['io']
            if io is not None:
                obs, outs, extra = io
                if self.io_layout is None:
                    self.io_first = self.frames
                    self.io_layout = dict(obs=int(obs.size), outputs=[[n, int(r.size)] for n, r in outs],
                                          extra=sorted(extra))
                width = self.io_layout['obs'] + sum(w for _, w in self.io_layout['outputs'])
                row = np.concatenate([obs, *[r for _, r in outs]]).astype('<f4')
                if row.size == width:
                    self.io_file.write(row.tobytes())
                    self.io_extra.append([round(extra.get(k, float('nan')), 3) for k in self.io_layout['extra']])
                    self.io_rows += [1]
            self.frames += 1

        def close(self):
            if getattr(self, 'io_file', None):
                self.io_file.close()
                self.io_file = None
            if self.ff and self.ff.stdin:
                self.ff.stdin.close()
                self.ff.wait()
                self.ff = None

        # attributes some callers poke at
        @property
        def user_scn(self):
            return types.SimpleNamespace(ngeom=0)

    def launch_passive(model, data, *args, **kw):
        return Recorder(model, data)

    fake = types.ModuleType('mujoco.viewer')
    fake.launch_passive = launch_passive
    sys.modules['mujoco.viewer'] = fake
    mujoco.viewer = fake
    try:
        import rl.core.viewer as rv
        rv.launch_passive = launch_passive
    except Exception as exc:  # module layout differs: the sim2sim path above still records
        print(f'[render] note: rl.core.viewer not patched ({exc})', flush=True)
    # Virtual clock: the replay loops pace themselves with time.sleep(policy_dt - elapsed). Sleeping only advances
    # this clock, so the recording runs as fast as the CPU allows while every wall-time wait in the loop (the
    # 1 s pause after a fall, for example) still lasts the right number of frames.
    clock = {'t': time.monotonic()}

    def fake_sleep(s):
        clock['t'] += max(0.0, float(s))

    time.sleep = fake_sleep
    time.monotonic = lambda: clock['t']

    argv = ['tools/sim2sim.py', '--policy', str(Path(a.policy).resolve()), '--steps', str(a.steps)]
    if a.command is not None:
        argv += ['--command', *map(str, a.command)]
    if a.delay_ms is not None:
        argv += ['--delay-ms', str(a.delay_ms)]
    sys.argv = argv
    t0 = time.time()
    err = None
    try:
        runpy.run_path(str(repo / 'tools' / 'sim2sim.py'), run_name='__main__')
    except SystemExit as exc:
        if exc.code not in (None, 0):
            err = f'sim2sim exited with {exc.code}'
    rec = state['rec']
    if rec is None:
        raise SystemExit(err or 'sim2sim never opened a viewer: nothing recorded')
    rec.close()
    m = rec.model
    name = lambda t, i: mujoco.mj_id2name(m, t, i) or f'#{i}'
    joints = dict(
        schema='mozi-console.joints/v1',
        fps=a.fps,
        n_frames=rec.frames,
        joint_names=[name(mujoco.mjtObj.mjOBJ_JOINT, j) for j in rec.joints],
        joint_range=[[round(float(x), 4) for x in m.jnt_range[j]] if m.jnt_limited[j] else None for j in rec.joints],
        joint_body=[int(m.jnt_bodyid[j]) - 1 for j in rec.joints],
        body_names=[name(mujoco.mjtObj.mjOBJ_BODY, b) for b in range(1, m.nbody)],
        body_parent=[int(m.body_parentid[b]) - 1 for b in range(1, m.nbody)],
        qpos=rec.qpos, qvel=rec.qvel, torque=rec.torque, xpos=rec.xpos, root=rec.root,
    )
    if rec.io_layout and len(rec.io_rows) == rec.frames - rec.io_first:
        joints['io'] = dict(rec.io_layout, file='io.f32', dtype='float32-le', rows=len(rec.io_rows), first_frame=rec.io_first,
                            width=rec.io_layout['obs'] + sum(w for _, w in rec.io_layout['outputs']),
                            extra_values=rec.io_extra)
    else:
        (out / 'io.f32').unlink(missing_ok=True)
    (out / 'joints.json').write_text(json.dumps(joints, separators=(',', ':')))
    meta = dict(policy=a.policy, steps=a.steps, frames=rec.frames, command=a.command, fps=a.fps,
                size=[a.width, a.height], seconds=round(time.time() - t0, 1), created=time.time(), error=err)
    (out / 'meta.json').write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    print(f'[render] wrote {rec.frames} frames to {out}', flush=True)
    if err:
        raise SystemExit(err)


if __name__ == '__main__':
    main()
