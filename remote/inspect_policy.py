#!/usr/bin/env python3
"""Describe what a MOZI policy takes in and gives out. Runs in the training env (needs onnx + onnxruntime).

    python inspect_policy.py <repo> <rl/runs/.../policy.json>

Prints one JSON object: the ONNX graph's inputs / outputs (names, shapes), its metadata, parameter counts, and an
observation layout: which slice of the input vector holds which quantity, for how many history frames, in what unit.
The layout is derived from the policy's own metadata (observation_names, term_widths, history_length, input_dim ...)
and the constants of the repo's tools/sim2sim.py, then checked against the real input width; if they don't add up
it says so instead of guessing.
"""
import hashlib
import json
import re
import sys
from pathlib import Path

DESC = {
    'projected_gravity': ('重力方向在躯干坐标系下的投影（单位向量）。站直时约为 (0, 0, -1)，身体前倾 / 侧倾时 x、y 分量变大', '单位向量'),
    'base_ang_vel': ('躯干角速度（陀螺仪）', 'rad/s'),
    'joint_pos': ('各关节角度减去默认姿态 default_joint_pos', 'rad'),
    'joint_vel': ('各关节角速度', 'rad/s'),
    'actions': ('上一步策略输出的动作', '无量纲'),
    'command_twist': ('速度指令：前进速度 vx、横移速度 vy、转向角速度 yaw_rate', 'm/s, m/s, rad/s'),
    'command_motion': ('参考动作的未来窗口：每帧先 {A} 个目标关节角，再 {A} 个目标关节角速度', 'rad, rad/s'),
    'motion_anchor_ori_b': ('参考动作未来窗口里躯干（trunk）的目标姿态，相对当前躯干的旋转，6D 表示（旋转矩阵前两列）', '无量纲'),
    'gait_phase': ('步态相位 sin / cos', '无量纲'),
}


def csv(s):
    return [x for x in str(s).split(',') if x != ''] if s is not None else []


def num_list(s):
    try:
        return [float(x) for x in csv(s)]
    except ValueError:
        return None


def jload(s, default=None):
    try:
        return json.loads(s)
    except (TypeError, ValueError):
        return default


def sim_const(repo, name, default):
    try:
        m = re.search(rf'^{name}\s*=\s*(\d+)', (repo / 'tools' / 'sim2sim.py').read_text(), re.M)
        return int(m.group(1)) if m else default
    except OSError:
        return default


def layout_supermimic(meta, in_dim, A, repo):
    names = jload(meta.get('observation_names'), [])
    hist = jload(meta.get('observation_history_lengths'), [])
    widths = jload(meta.get('term_widths'), [])
    H = int(meta.get('history_length', 1))
    stride = sim_const(repo, 'GOAL_FRAME_STRIDE', None)
    segs, off = [], 0
    for i, w in enumerate(widths):  # proprio terms, term-major: term k for H frames, oldest first
        n = names[i]
        d, unit = DESC.get(n, ('', ''))
        segs.append(dict(name=n, offset=off, width=w * H, per_frame=w, frames=H, group='本体感知历史',
                         desc=f'{d}；最近 {H} 个控制步（{H * 20} ms），最旧的在前', unit=unit, per_joint=(w == A)))
        off += w * H
    rest = in_dim - off
    G = rest // (2 * A + 6) if (2 * A + 6) else 0
    if G * (2 * A + 6) == rest and G > 0:
        d, unit = DESC['command_motion']
        span = f'，相邻两帧间隔 {stride} 个参考帧（{stride * 20} ms），覆盖未来 {(G - 1) * stride * 20} ms' if stride else ''
        segs.append(dict(name='command', offset=off, width=G * 2 * A, per_frame=2 * A, frames=G, group='参考动作（未来）',
                         desc=d.format(A=A) + f'；共 {G} 帧{span}', unit=unit, per_joint=True, split=[A, A]))
        off += G * 2 * A
        d, unit = DESC['motion_anchor_ori_b']
        segs.append(dict(name='motion_anchor_ori_b', offset=off, width=G * 6, per_frame=6, frames=G, group='参考动作（未来）',
                         desc=d + f'；共 {G} 帧', unit=unit))
        off += G * 6
    return segs, off


def layout_velocity(meta, in_dim, A):
    names = csv(meta.get('observation_names'))
    segs, off = [], 0
    for n in names:
        if n in ('joint_pos', 'joint_vel', 'actions'):
            w = A
        elif n == 'command':
            w = 3
        elif n == 'gait_phase':
            w = 2
        else:
            w = 3
        key = 'command_twist' if n == 'command' else n
        d, unit = DESC.get(key, ('', ''))
        segs.append(dict(name=n, offset=off, width=w, per_frame=w, frames=1, group='当前观测', desc=d, unit=unit,
                         per_joint=(w == A), labels=(['vx', 'vy', 'yaw_rate'] if n == 'command' else
                                                     ['x', 'y', 'z'] if w == 3 else None)))
        off += w
    return segs, off


def main():
    repo, rel = Path(sys.argv[1]), sys.argv[2]
    pj = repo / rel
    doc = json.loads(pj.read_text())
    onnx_file = pj.parent / ((doc.get('onnx') or {}).get('file') or 'policy.onnx')
    import onnx
    import onnxruntime as ort
    import numpy as np
    model = onnx.load(str(onnx_file))
    sess = ort.InferenceSession(str(onnx_file), providers=['CPUExecutionProvider'])
    meta = sess.get_modelmeta().custom_metadata_map
    contract = doc.get('training_contract') or {}
    for k, v in contract.items():  # policy.json may carry fields the onnx metadata does not
        if isinstance(v, (str, int, float)):
            meta.setdefault(k, str(v))
    io = lambda xs: [dict(name=x.name, shape=[d if isinstance(d, int) else str(d) for d in x.shape], type=x.type) for x in xs]
    inputs, outputs = io(sess.get_inputs()), io(sess.get_outputs())
    params, buffers = 0, []
    for t in model.graph.initializer:
        n = int(np.prod(t.dims)) if t.dims else 1
        if t.name.startswith('_') and t.dims and len(t.dims) >= 2 and t.dims[0] > 100:
            buffers.append(dict(name=t.name.lstrip('_'), shape=list(t.dims)))
        else:
            params += n
    ops = {}
    for nd in model.graph.node:
        ops[nd.op_type] = ops.get(nd.op_type, 0) + 1
    # dense layers in graph order: Gemm / MatMul weights give in -> out widths
    inits = {t.name: list(t.dims) for t in model.graph.initializer}
    layers = []
    for nd in model.graph.node:
        if nd.op_type in ('Gemm', 'MatMul') and len(nd.input) > 1 and nd.input[1] in inits and len(inits[nd.input[1]]) == 2:
            a, b = inits[nd.input[1]]
            transb = any(at.name == 'transB' and at.i for at in nd.attribute)
            layers.append([b, a] if transb else [a, b])
    acts = [o for o in ('Elu', 'Relu', 'Tanh', 'Erf', 'Sigmoid', 'LayerNormalization') if o in ops]
    obs_in = next((x for x in inputs if x['name'] == 'obs'), inputs[0])
    in_dim = obs_in['shape'][-1]
    act_out = next((x for x in outputs if x['name'] == 'actions'), outputs[0])
    A = act_out['shape'][-1]
    joints = csv(meta.get('action_joint_names') or meta.get('joint_names'))
    if len(joints) == A + 1 and joints[0] == 'head':  # mjlab walk: head is not driven by the policy
        joints = joints[1:]
    family = 'supermimic' if meta.get('task') == 'supermimic' or meta.get('contract_version', '').startswith('mozi-supermimic') else 'velocity'
    segs, total = (layout_supermimic(meta, in_dim, A, repo) if family == 'supermimic' else layout_velocity(meta, in_dim, A))
    default = num_list(meta.get('default_joint_pos')) or []
    all_joint_names = csv(meta.get('joint_names'))
    if len(default) == len(all_joint_names) and len(default) != A:
        dmap = dict(zip(all_joint_names, default))
        default = [dmap.get(j, 0.0) for j in joints]
    scale = num_list(meta.get('action_scale')) or []
    if len(scale) == 1:
        scale = scale * A
    limits = jload(meta.get('joint_limits'), {}) or {}
    kp = num_list(meta.get('kp_fw_per_joint')) or []
    out = dict(
        ok=True, family=family, policy=rel, onnx=str(onnx_file.relative_to(repo)),
        onnx_bytes=onnx_file.stat().st_size, sha256=hashlib.sha256(onnx_file.read_bytes()).hexdigest()[:16],
        opset=[dict(domain=o.domain or 'ai.onnx', version=o.version) for o in model.opset_import],
        producer=f'{model.producer_name} {model.producer_version}'.strip(),
        inputs=inputs, outputs=outputs, params=params, layers=layers,
        activations=['GELU' if a == 'Erf' else a for a in acts], buffers=buffers, ops=dict(sorted(ops.items(), key=lambda x: -x[1])),
        obs_dim=in_dim, act_dim=A, joints=joints, layout=segs, layout_total=total, layout_ok=(total == in_dim),
        action=dict(default=default if len(default) == A else None, scale=scale if len(scale) == A else None,
                    clip=float(meta['action_clip']) if meta.get('action_clip') else None,
                    limits=[limits.get(j) for j in joints] if limits else None, kp=kp if len(kp) == A else None,
                    semantics=meta.get('action_semantics') or ('target = default_joint_pos + action_scale × action'
                                                                if family == 'velocity' else None)),
        meta=meta, role=doc.get('role'), schema=doc.get('schema'),
    )
    print(json.dumps(out, ensure_ascii=False))


if __name__ == '__main__':
    main()
