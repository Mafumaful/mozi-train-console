'use strict';
// 推理: what a policy takes in and gives out.
// The server reads the ONNX in the training env (/api/policy/inspect): inputs / outputs, metadata, layer widths and an
// observation layout (which slice of the input vector is which quantity). "逐帧数据" replays the exact vectors that
// were fed to / returned by the policy during a rendered rollout (io.f32, written by render_rollout.py).
(() => {
  const DEG = 180 / Math.PI;
  const SEG_COLORS = ['#4d82f9', '#12b987', '#e8a426', '#a855f7', '#ef4164', '#0ea5e9', '#f97316', '#84cc16', '#64748b'];
  const OUT_DESC = {
    actions: '动作：每个关节一个数。换算成关节目标角见「动作映射」',
    joint_pos: '模型内置的参考动作在 time_step 这一帧的关节角（rad）。部署端用它拼下一步的观测，不用于控制',
    joint_vel: '参考动作在 time_step 帧的关节角速度（rad/s）',
    body_pos_w: '参考动作在该帧各 body 的世界坐标位置（m）',
    body_quat_w: '参考动作在该帧各 body 的世界姿态四元数 (w, x, y, z)',
    body_lin_vel_w: '参考动作在该帧各 body 的线速度（m/s）',
    body_ang_vel_w: '参考动作在该帧各 body 的角速度（rad/s）',
  };
  const IN_DESC = {
    obs: '观测向量，各段含义见「观测布局」',
    time_step: '参考动作的帧号（50 Hz 计数）。模型内部用它查内置的参考动作表，输出对应帧的参考值',
  };
  let cur = null, segSel = 0, live = null, lf = 0, playing = false, lastT = 0;

  const fmt = (v, d = 3) => v == null || Number.isNaN(v) ? '—' : (+v).toFixed(d);
  const shape = s => '[' + s.join(' × ') + ']';
  const td = (t, cls) => node('td', t, cls);
  const tr = (...cells) => { const r = node('tr'); cells.forEach(c => r.append(c instanceof Node ? c : td(c))); return r; };
  const codeTd = t => { const x = node('td'); x.append(node('code', t)); return x; };

  // ---------------------------------------------------------------- policy list
  function renderList() {
    const pols = (window.catalogData && window.catalogData().policies) || [];
    const el = $('inf-list');
    const sig = pols.map(p => p.path).join() + (cur && cur.policy);
    if (el.dataset.sig === sig) return;
    el.dataset.sig = sig;
    if (!pols.length) { el.replaceChildren(node('div', '还没有导出的 policy.json', 'empty')); return; }
    el.replaceChildren(...pols.map(p => {
      const d = node('div', null, 'jobcard' + (cur && cur.policy === p.path ? ' sel' : ''));
      const top = node('div', null, 'top'); top.append(node('b', p.path.replace('rl/runs/', '').replace('/policy.json', '')));
      d.append(top);
      const f = node('div', null, 'facts'); f.append(node('span', p.role === 'playback' ? '舞蹈 / 动作模仿' : p.role === 'velocity' ? '速度控制（walk）' : (p.role || '—')), node('span', fmtTime(p.mtime)));
      d.append(f);
      d.onclick = () => load(p.path);
      return d;
    }));
  }

  async function load(path, refresh) {
    $('inf-title').textContent = '读取中… ' + path.replace('rl/runs/', '');
    try {
      cur = await progress.track(api('/api/policy/inspect', {path, refresh: !!refresh}), '读取模型结构');
    } catch (e) { toast(e.message, true); $('inf-title').textContent = '读取失败'; return; }
    localStorage.setItem('mtc-infer', path);
    segSel = 0; live = null;
    $('inf-list').dataset.sig = '';
    renderList(); renderAll();
  }

  // ---------------------------------------------------------------- views
  function renderAll() {
    const c = cur;
    $('inf-title').textContent = c.policy.replace('rl/runs/', '').replace('/policy.json', '') + (c.family === 'supermimic' ? ' · 动作模仿' : ' · 速度控制');
    renderIO(c); renderObs(c); renderAct(c); renderMeta(c); renderFlow(c); renderLiveSel(c);
  }

  function renderIO(c) {
    const box = $('inf-io'); box.className = '';
    const tIn = node('table', null, 'dense'); tIn.innerHTML = '<thead><tr><th>输入</th><th>形状</th><th>类型</th><th>含义</th></tr></thead>';
    const bi = node('tbody'); c.inputs.forEach(i => bi.append(tr(codeTd(i.name), node('td', shape(i.shape), 'mono'), i.type.replace('tensor(', '').replace(')', ''), IN_DESC[i.name] || '—'))); tIn.append(bi);
    const tOut = node('table', null, 'dense'); tOut.innerHTML = '<thead><tr><th>输出</th><th>形状</th><th>类型</th><th>含义</th></tr></thead>';
    const bo = node('tbody'); c.outputs.forEach(o => bo.append(tr(codeTd(o.name), node('td', shape(o.shape), 'mono'), o.type.replace('tensor(', '').replace(')', ''), OUT_DESC[o.name] || '—'))); tOut.append(bo);
    const net = node('div', null, 'net');
    // graph order; SuperMimic has separate encoder branches, so show each layer's in → out instead of one chain
    c.layers.forEach(([i, o]) => net.append(node('span', `${i} → ${o}`, 'lay')));
    const widths = c.layers;
    const kv = node('dl', null, 'kv');
    const add = (k, v) => kv.append(node('dt', k), node('dd', v));
    add('网络', widths.length ? `${c.layers.length} 个全连接层，激活 / 归一化：${c.activations.join('、') || '—'}` : '—');
    add('参数量', (c.params / 1e6).toFixed(3) + ' M（' + c.params.toLocaleString() + '）');
    if (c.buffers.length) add('内置参考动作', c.buffers.map(b => `${b.name} ${shape(b.shape)}`).join('；') + `（共 ${c.buffers[0].shape[0]} 帧，随模型一起导出）`);
    add('ONNX 文件', `${c.onnx}（${fmtBytes(c.onnx_bytes)}，sha256 ${c.sha256}…）`);
    add('opset', c.opset.map(o => `${o.domain} ${o.version}`).join('，') + (c.producer ? ` · ${c.producer}` : ''));
    add('算子', Object.entries(c.ops).map(([k, v]) => `${k}×${v}`).join(' '));
    box.replaceChildren(node('h3', '输入', 'io-h'), tIn, node('h3', '输出', 'io-h'), tOut, node('h3', '网络结构（各全连接层的输入 → 输出宽度，按计算图顺序）', 'io-h'), net, kv);
  }

  function segLabel(s) { return s.frames > 1 ? `${s.per_frame} × ${s.frames}` : `${s.width}`; }

  function renderObs(c) {
    const bar = $('inf-bar');
    bar.replaceChildren(...c.layout.map((s, i) => {
      const d = node('div', s.width / c.obs_dim > 0.05 ? `${s.name} ${s.width}` : ''); d.style.flex = s.width; d.style.background = SEG_COLORS[i % SEG_COLORS.length];
      d.title = `${s.name}：[${s.offset}, ${s.offset + s.width})，${segLabel(s)} = ${s.width} 维`; d.classList.toggle('sel', i === segSel);
      d.onclick = () => { segSel = i; renderObs(c); drawHeat(); }; return d;
    }));
    const rows = c.layout.map((s, i) => {
      const name = node('td'); const sw = node('span', null, 'sw-i'); sw.style.background = SEG_COLORS[i % SEG_COLORS.length]; name.append(sw, node('code', s.name));
      const r = tr(node('td', `${s.offset}–${s.offset + s.width - 1}`, 'mono'), name, node('td', `${segLabel(s)}${s.frames > 1 ? ' = ' + s.width : ''}`, 'num mono'), s.group, s.desc, s.unit || '—');
      r.style.cursor = 'pointer'; if (i === segSel) r.classList.add('sel'); r.onclick = () => { segSel = i; renderObs(c); drawHeat(); }; return r;
    });
    if (!c.layout_ok) rows.push(tr(node('td', `⚠ 按元数据推出的布局共 ${c.layout_total} 维，和模型实际输入 ${c.obs_dim} 维对不上；上表仅供参考`, 'bad')));
    rows.push(tr(node('td', `合计 ${c.obs_dim} 维`, 'muted')));
    $('inf-segs').replaceChildren(...rows);
  }

  function renderAct(c) {
    const a = c.action, clip = a.clip;
    $('inf-formula').innerHTML = '';
    const lines = [`输出 actions：${c.act_dim} 维，每个关节一个数（顺序见下表）。`,
      `关节目标角 = ${a.semantics || '—'}`,
      c.family === 'supermimic' ? '目标角每 20 ms 更新一次，经过 4–12 个物理子步（16–48 ms）的延迟后交给电机的位置环（BAM HD1910M 模型，固件 Kp 见下表）。' :
        `目标角每 20 ms 更新一次，交给电机的 PD 位置环。${c.joints.length < 19 ? '头部不由策略控制，固定在 0。' : ''}`];
    $('inf-formula').append(...lines.map(l => node('div', l)));
    $('inf-acts').replaceChildren(...c.joints.map((j, i) => {
      const def = a.default ? a.default[i] : 0, sc = a.scale ? a.scale[i] : null, lim = a.limits ? a.limits[i] : null;
      let reach = '—';
      if (sc != null && clip) { let lo = def - sc * clip, hi = def + sc * clip; if (lim) { lo = Math.max(lo, lim[0]); hi = Math.min(hi, lim[1]); } reach = `${(lo * DEG).toFixed(0)} ~ ${(hi * DEG).toFixed(0)}`; }
      else if (sc != null) reach = `${(def * DEG).toFixed(1)} + ${(sc * DEG).toFixed(1)}° × a（不截断）`;
      return tr(node('td', i, 'num'), node('td', j), node('td', (def * DEG).toFixed(1), 'num mono'), node('td', sc != null ? sc : '—', 'num mono'), node('td', reach, 'num mono'),
        node('td', lim ? `${(lim[0] * DEG).toFixed(0)} ~ ${(lim[1] * DEG).toFixed(0)}` : '—', 'num mono'), node('td', a.kp ? a.kp[i] : '—', 'num mono'));
    }));
  }

  function renderMeta(c) {
    const keys = Object.keys(c.meta).sort();
    $('inf-meta').replaceChildren(...keys.flatMap(k => { const dd = node('dd'); dd.append(node('code', c.meta[k])); return [node('dt', k), dd]; }));
  }

  function renderFlow(c) {
    const m = c.meta, H = +m.history_length || 1, dt = +m.policy_dt || 0.02;
    const li = (t, d) => { const x = node('li'); x.append(node('b', t)); if (d) x.append(node('span', d)); return x; };
    const items = c.family === 'supermimic' ? [
      li('读传感器', `IMU（${m.gyro_frame || 'trunk'} 系角速度、重力方向）、${c.act_dim} 个关节编码器（角速度用${m.joint_vel_source === 'encoder_fd' ? '相邻两步角度差分' : '电机反馈'}）`),
      li(`拼观测 obs（${c.obs_dim} 维）`, `本体感知 ${m.proprio_obs_dim || '—'} 维 × 最近 ${H} 步，加上参考动作未来窗口的目标关节角 / 角速度和躯干目标姿态`),
      li('运行 ONNX', `输入 obs 和 time_step（参考帧号），输出 ${c.act_dim} 维动作，同时输出该帧的参考动作`),
      li('动作 → 目标角', `截断到 ±${c.action.clip}，乘 action_scale 加默认姿态，再截断到关节限位`),
      li('电机执行', `目标角送到电机位置环；仿真里模拟 ${m.delay_min_ms || '?'}–${m.delay_max_ms || '?'} ms 延迟（标称 ${m.delay_nominal_ms || '?'} ms）`),
      li('下一步', `time_step + 1，每 ${dt * 1000} ms（${Math.round(1 / dt)} Hz）重复一次`)] : [
      li('读传感器', 'IMU（角速度、重力方向）、关节编码器（角度、角速度）'),
      li(`拼观测 obs（${c.obs_dim} 维）`, '当前一步的本体感知加速度指令 (vx, vy, yaw_rate)，没有历史'),
      li('运行 ONNX', `输出 ${c.act_dim} 维动作（不含头部）`),
      li('动作 → 目标角', '目标角 = 默认姿态 + action_scale × action'),
      li('电机执行', `目标角送到电机 PD 位置环，每 ${dt * 1000} ms（${Math.round(1 / dt)} Hz）一次`)];
    $('inf-flow').replaceChildren(...items);
    const facts = [['机器人', m.robot], ['控制频率', `${Math.round(1 / dt)} Hz`], ['观测历史', H > 1 ? `${H} 步` : '无'], ['参考动作', m.motion_length ? `${m.motion_length} 帧${m.cyclic_motion === 'true' ? '，循环' : ''}` : null],
      ['ONNX 与 PyTorch 误差', m.onnx_max_abs_error ? (+m.onnx_max_abs_error).toExponential(1) : null], ['部署状态', m.deployment_status === 'candidate_not_hardware_validated' ? '候选，未经实机验证' : m.deployment_status],
      ['合约版本', m.contract_version], ['训练迭代', m.checkpoint_iteration]].filter(x => x[1] != null && x[1] !== '');
    $('inf-facts').replaceChildren(...facts.flatMap(([k, v]) => [node('dt', k), node('dd', String(v))]));
  }

  // ---------------------------------------------------------------- 逐帧数据 (io.f32 of a rendered rollout)
  function renderLiveSel(c) {
    const sel = $('inf-render');
    const opts = (c.renders || []);
    sel.replaceChildren(...opts.map(id => { const o = node('option', id.replace('render_', '')); o.value = id; return o; }));
    if (!opts.length) { showLiveEmpty('这个策略还没有本机回放。到「结果 · 策略」点「🎬 生成回放」，渲染时会顺带记录每一步的真实输入和输出。'); return; }
    loadLive(opts[0]);
  }
  function showLiveEmpty(msg) { $('inf-live-empty').textContent = msg; $('inf-live-empty').style.display = msg ? '' : 'none'; $('inf-live').style.display = msg ? 'none' : ''; }

  async function loadLive(id) {
    try {
      const J = await (await fetch(`/media/renders/${id}/joints.json`)).json();
      if (!J.io) { live = null; showLiveEmpty('这个回放是旧版本渲染的，没有记录输入输出。重新「生成回放」一次即可。'); return; }
      const buf = await (await fetch(`/media/renders/${id}/io.f32`)).arrayBuffer();
      live = {J, io: J.io, data: new Float32Array(buf), id};
      if (live.io.obs !== cur.obs_dim) { showLiveEmpty(`记录的输入是 ${live.io.obs} 维，和模型 ${cur.obs_dim} 维不一致`); return; }
      // per-segment normalisation over the whole rollout so colours are comparable across frames
      live.segMax = cur.layout.map(s => { let m = 1e-6; for (let r = 0; r < live.io.rows; r++) { const o = r * live.io.width + s.offset; for (let k = 0; k < s.width; k++) m = Math.max(m, Math.abs(live.data[o + k])); } return m; });
      showLiveEmpty('');
      $('inf-scrub').max = live.io.rows - 1; lf = Math.min(lf, live.io.rows - 1);
      drawLive();
    } catch (e) { showLiveEmpty('读取逐帧数据失败：' + e.message); }
  }

  function rowAt(r) { const o = r * live.io.width; return live.data.subarray(o, o + live.io.width); }
  function outAt(row, name) { let off = live.io.obs; for (const [n, w] of live.io.outputs) { if (n === name) return row.subarray(off, off + w); off += w; } return null; }

  function heatColor(v) { // diverging blue-white-red
    const t = Math.max(-1, Math.min(1, v)), a = Math.abs(t);
    return t >= 0 ? `rgb(${255},${Math.round(255 - 190 * a)},${Math.round(255 - 200 * a)})` : `rgb(${Math.round(255 - 200 * a)},${Math.round(255 - 140 * a)},255)`;
  }

  function drawHeat() {
    const cv = $('inf-heat'); if (!live || !cur || !cv.offsetParent) return;
    const dpr = devicePixelRatio || 1, W = cv.clientWidth, H = cv.clientHeight;
    cv.width = W * dpr; cv.height = H * dpr; const g = cv.getContext('2d'); g.scale(dpr, dpr); g.clearRect(0, 0, W, H);
    const row = rowAt(lf), segs = cur.layout, labW = 150, pad = 4;
    // each segment is a block of (frames) rows × (per_frame) columns; block heights share the canvas by frame count
    const totalRows = segs.reduce((n, s) => n + s.frames, 0) + segs.length * 0.6;
    const rh = Math.max(3, (H - pad * 2) / totalRows);
    const txt = getComputedStyle(document.body).color;
    g.font = '10.5px system-ui'; g.textBaseline = 'middle';
    let y = pad; live.hit = [];
    segs.forEach((s, i) => {
      const cw = (W - labW - pad) / s.per_frame, max = live.segMax[i];
      g.fillStyle = SEG_COLORS[i % SEG_COLORS.length]; g.fillRect(4, y, 4, rh * s.frames);
      g.fillStyle = txt; g.globalAlpha = i === segSel ? 1 : .75; g.fillText(`${s.name}${s.frames > 1 ? ' ×' + s.frames : ''}`, 12, y + rh * s.frames / 2); g.globalAlpha = 1;
      for (let f = 0; f < s.frames; f++) for (let k = 0; k < s.per_frame; k++) {
        const v = row[s.offset + f * s.per_frame + k] / max;
        g.fillStyle = heatColor(v); g.fillRect(labW + k * cw, y + f * rh, Math.max(1, cw - (cw > 4 ? 1 : 0)), Math.max(1, rh - (rh > 4 ? 1 : 0)));
      }
      live.hit.push({s, i, y0: y, y1: y + rh * s.frames, cw, rh});
      if (i === segSel) { g.strokeStyle = txt; g.lineWidth = 1.5; g.strokeRect(labW - 1, y - 1, W - labW - pad + 2, rh * s.frames + 2); }
      y += rh * (s.frames + 0.6);
    });
  }

  function obsElemLabel(s, f, k) {
    let what = s.name, lab = null;
    if (s.split) { const A = s.split[0]; lab = (k < A ? '目标角 ' : '目标角速度 ') + cur.joints[k % A]; what = `未来第 ${f + 1} 帧`; }
    else if (s.per_joint) lab = cur.joints[k];
    else if (s.name === 'motion_anchor_ori_b') { lab = ['R00', 'R01', 'R10', 'R11', 'R20', 'R21'][k]; what = `未来第 ${f + 1} 帧`; }
    else if (s.labels) lab = s.labels[k];
    else lab = ['x', 'y', 'z'][k] || '#' + k;
    if (!s.split && s.frames > 1 && s.name !== 'motion_anchor_ori_b') what = `${s.name} · 历史第 ${f + 1}/${s.frames} 步`;
    return `${what} · ${lab}`;
  }

  $('inf-heat').addEventListener('mousemove', e => {
    if (!live || !live.hit) return;
    const r = e.target.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
    const h = live.hit.find(h => y >= h.y0 && y < h.y1); if (!h || x < 150) { $('inf-hover').textContent = ''; return; }
    const f = Math.floor((y - h.y0) / h.rh), k = Math.floor((x - 150) / h.cw); if (k >= h.s.per_frame) return;
    const idx = h.s.offset + f * h.s.per_frame + k;
    $('inf-hover').textContent = `obs[${idx}] ${obsElemLabel(h.s, f, k)} = ${fmt(rowAt(lf)[idx], 4)}`;
  });
  $('inf-heat').addEventListener('click', e => { if (!live || !live.hit) return; const y = e.clientY - e.target.getBoundingClientRect().top; const h = live.hit.find(h => y >= h.y0 && y < h.y1); if (h) { segSel = h.i; renderObs(cur); drawHeat(); } });

  function drawLive() {
    if (!live) return;
    const fps = live.J.fps || 50, frame = lf + (live.io.first_frame || 0);
    $('inf-scrub').value = lf;
    $('inf-frame').textContent = `帧 ${frame} · ${(frame / fps).toFixed(2)} s${live.io.extra.length ? ' · ' + live.io.extra.map((k, i) => `${k}=${live.io.extra_values[lf][i]}`).join(' ') : ''}`;
    drawHeat();
    const row = rowAt(lf), act = outAt(row, 'actions') || row.subarray(live.io.obs, live.io.obs + cur.act_dim), ref = outAt(row, 'joint_pos');
    const a = cur.action, clip = a.clip, qnames = live.J.joint_names, q = live.J.qpos[frame] || [];
    // the reference buffers inside the ONNX follow the motion file's (tree) joint order, not the action order
    const refOrder = (cur.meta.tree_joint_names || cur.meta.joint_names || '').split(',');
    const refIdx = cur.joints.map(j => refOrder.indexOf(j));
    $('inf-live-acts').replaceChildren(...cur.joints.map((j, i) => {
      const raw = act[i], ac = clip ? Math.max(-clip, Math.min(clip, raw)) : raw;
      let tgt = (a.default ? a.default[i] : 0) + (a.scale ? a.scale[i] : 1) * ac;
      if (a.limits && a.limits[i]) tgt = Math.max(a.limits[i][0], Math.min(a.limits[i][1], tgt));
      const qi = qnames.indexOf(j);
      const bar = node('span', null, 'cbar' + (clip && Math.abs(raw) >= clip ? ' sat' : '')); const fill = node('i');
      const fr = Math.max(-1, Math.min(1, raw / (clip || 3))); fill.style.left = (50 + Math.min(0, fr) * 50) + '%'; fill.style.width = Math.abs(fr) * 50 + '%'; fill.style.background = 'var(--accent, #4d82f9)'; bar.append(fill);
      bar.title = clip && Math.abs(raw) >= clip ? `超出 ±${clip}，被截断` : '';
      const cbar = node('td'); cbar.append(bar);
      return tr(node('td', j), node('td', fmt(raw, 2), 'num mono'), cbar, node('td', (tgt * DEG).toFixed(1), 'num mono'),
        node('td', qi >= 0 && q.length ? (q[qi] * DEG).toFixed(1) : '—', 'num mono'),
        node('td', ref && refIdx[i] >= 0 ? (ref[refIdx[i]] * DEG).toFixed(1) : '—', 'num mono'));
    }));
  }

  $('inf-scrub').addEventListener('input', e => { lf = +e.target.value; drawLive(); });
  $('inf-render').addEventListener('change', e => loadLive(e.target.value));
  $('inf-play').onclick = () => { playing = !playing; $('inf-play').textContent = playing ? '❚❚' : '▶'; if (playing) { lastT = 0; requestAnimationFrame(tick); } };
  function tick(t) {
    if (!playing || !live) return;
    if (!lastT || t - lastT >= 1000 / (live.J.fps || 50)) { lastT = t; lf = (lf + 1) % live.io.rows; drawLive(); }
    requestAnimationFrame(tick);
  }
  document.addEventListener('keydown', e => {
    if (!$('infer').classList.contains('active') || !live || /INPUT|SELECT|TEXTAREA/.test(e.target.tagName)) return;
    if (e.key === ',') { lf = Math.max(0, lf - 1); drawLive(); } else if (e.key === '.') { lf = Math.min(live.io.rows - 1, lf + 1); drawLive(); }
    else if (e.key === ' ') { e.preventDefault(); $('inf-play').click(); }
  });
  window.addEventListener('resize', drawHeat);
  window.addEventListener('subshown', e => { if (e.detail.group === 'inf') drawHeat(); });
  window.addEventListener('catalog', renderList);
  window.addEventListener('tabshown', e => {
    if (e.detail !== 'infer') return;
    renderList();
    const saved = localStorage.getItem('mtc-infer');
    const pols = (window.catalogData && window.catalogData().policies) || [];
    if (!cur && pols.length) load(pols.some(p => p.path === saved) ? saved : pols[0].path);
    drawHeat();
  });
})();
