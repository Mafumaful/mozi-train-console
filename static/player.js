'use strict';
// 回放 · 关节: plays a rendered rollout and keeps the joint table, joint curves and the 3D skeleton on the same frame.
// Frame i of video.mp4 and row i of joints.json are the same simulation instant (render_rollout.py writes one of each
// per policy step), so the frame index is floor(video.currentTime * fps).
(() => {
  const $ = id => document.getElementById(id);
  const DEG = 180 / Math.PI;
  const PALETTE = ['#4d82f9', '#ef4164', '#12b987', '#e8a426', '#a855f7', '#f97316', '#0ea5e9', '#84cc16'];
  let J = null, rid = null, frame = 0, picked = [], kind = 'qpos', rows = [];
  let view = {yaw: -0.7, pitch: 0.35, zoom: 1};
  const video = $('video');

  function renderList(s) {
    const list = s.renders, el = $('renders');
    if (!list.length) { el.replaceChildren(node('div', '还没有回放。到「结果与导出」选一个 policy.json 点「生成回放」。', 'empty')); return; }
    const sig = list.map(r => r.id).join() + rid;
    if (el.dataset.sig === sig) return;
    el.dataset.sig = sig;
    el.replaceChildren(...list.map(r => {
      const d = node('div', null, 'jobcard' + (r.id === rid ? ' sel' : ''));
      const top = node('div', null, 'top'); top.append(node('b', (r.policy || r.id).replace('rl/runs/', '').replace('/policy.json', '')));
      d.append(top);
      const f = node('div', null, 'facts');
      f.append(node('span', `${r.frames ?? '—'} 帧`), node('span', r.created ? new Date(r.created * 1000).toLocaleString('zh-CN', {hour12: false}) : '—'));
      if (r.command) f.append(node('span', `指令 ${r.command.join(' ')}`));
      if (r.error) f.append(node('span', `⚠ ${r.error}`));
      d.append(f);
      const acts = node('div', null, 'acts'); const del = node('button', '删除', 'small bad');
      del.onclick = async e => { e.stopPropagation(); if (!confirm(`删除本机的回放 ${r.id}？\n只删本机 /data/renders 下的副本，远端的不动。`)) return; try { await api('/api/render/delete', {id: r.id, confirm: true}); if (rid === r.id) rid = null; } catch (x) { toast(x.message, true); } };
      acts.append(del); d.append(acts);
      d.onclick = () => open(r.id);
      return d;
    }));
  }

  async function open(id) {
    rid = id; localStorage.setItem('mtc-render', id);
    $('renders').dataset.sig = '';
    try {
      J = await progress.track(api(`/media/renders/${encodeURIComponent(id)}/joints.json`), '读取关节数据');
    } catch (e) { toast(e.message, true); return; }
    rows = [];
    picked = J.joint_names.map((n, i) => i).filter(i => /knee|hip_pitch/.test(J.joint_names[i])).slice(0, 4);
    if (!picked.length) picked = [0];
    video.src = `/media/renders/${encodeURIComponent(id)}/video.mp4`;
    $('scrub').max = J.n_frames - 1;
    $('replay-title').textContent = '回放 · ' + id;
    $('replay-meta').textContent = `${J.n_frames} 帧 · ${J.fps} Hz · ${J.joint_names.length} 个关节 · ${(J.n_frames / J.fps).toFixed(1)} s`;
    buildTable(); setFrame(0, true); drawChart();
    if (window.S) renderList(window.S);
  }
  window.openRender = open;

  // ---------------------------------------------------------------- frame sync
  function setFrame(i, seekVideo) {
    if (!J) return;
    frame = Math.max(0, Math.min(J.n_frames - 1, i | 0));
    if (seekVideo) video.currentTime = (frame + 0.5) / J.fps;
    $('scrub').value = frame;
    $('hud').textContent = `帧 ${frame} / ${J.n_frames - 1} · t = ${(frame / J.fps).toFixed(2)} s`;
    updateTable(); drawSkeleton(); drawChart();
  }
  function tick() {
    if (J && !video.paused) {
      const f = Math.min(J.n_frames - 1, Math.floor(video.currentTime * J.fps));
      if (f !== frame) setFrame(f, false);
    }
    if (video.requestVideoFrameCallback && !video.paused) video.requestVideoFrameCallback(tick); else requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);
  video.addEventListener('play', () => { $('play').textContent = '❚❚ 暂停'; tick(); });
  video.addEventListener('pause', () => { $('play').textContent = '▶ 播放'; setFrame(Math.floor(video.currentTime * J.fps), false); });
  video.addEventListener('seeked', () => J && video.paused && setFrame(Math.min(J.n_frames - 1, Math.floor(video.currentTime * J.fps)), false));
  $('play').onclick = () => video.paused ? video.play() : video.pause();
  $('prev').onclick = () => { video.pause(); setFrame(frame - 1, true); };
  $('next').onclick = () => { video.pause(); setFrame(frame + 1, true); };
  $('scrub').oninput = () => { video.pause(); setFrame(+$('scrub').value, true); };
  $('rate').onchange = () => { video.playbackRate = +$('rate').value; };
  document.addEventListener('keydown', e => {
    if (!document.getElementById('replay').classList.contains('active') || /INPUT|SELECT|TEXTAREA/.test(e.target.tagName)) return;
    if (e.key === ' ') { e.preventDefault(); $('play').click(); }
    if (e.key === ',') $('prev').click();
    if (e.key === '.') $('next').click();
  });

  // ---------------------------------------------------------------- joint table
  function buildTable() {
    rows = J.joint_names.map((name, i) => {
      const tr = node('tr'), cb = document.createElement('input'); cb.type = 'checkbox'; cb.checked = picked.includes(i);
      cb.onchange = () => { picked = cb.checked ? [...picked, i] : picked.filter(x => x !== i); updatePickedStyle(); drawChart(); drawSkeleton(); };
      const td0 = node('td'); const lab = node('label', null, 'check'); lab.style.margin = '0'; const sw = node('span', null, 'sw');
      lab.append(cb, sw, name); td0.append(lab);
      const val = node('td', '', 'num mono'), barTd = node('td'), bar = node('div', null, 'jbar'), mark = node('i'), zero = node('s');
      bar.append(zero, mark); barTd.append(bar);
      const rng = J.joint_range[i];
      const rngTd = node('td', rng ? `${(rng[0] * DEG).toFixed(0)} ~ ${(rng[1] * DEG).toFixed(0)}` : '无限位', 'num mono');
      const vel = node('td', '', 'num mono'), tq = node('td', '', 'num mono');
      tr.append(td0, val, barTd, rngTd, vel, tq);
      return {tr, cb, sw, val, bar, mark, zero, vel, tq, rng};
    });
    $('jtable').replaceChildren(...rows.map(r => r.tr));
    updatePickedStyle();
  }
  function updatePickedStyle() {
    rows.forEach((r, i) => { const k = picked.indexOf(i); r.tr.classList.toggle('picked', k >= 0); r.sw.style.background = k >= 0 ? PALETTE[k % PALETTE.length] : 'transparent'; r.cb.checked = k >= 0; });
  }
  function updateTable() {
    const q = J.qpos[frame], v = J.qvel[frame], t = J.torque[frame];
    rows.forEach((r, i) => {
      r.val.textContent = (q[i] * DEG).toFixed(1);
      r.vel.textContent = v ? (v[i] * DEG).toFixed(0) : '—';
      r.tq.textContent = t ? t[i].toFixed(3) : '—';
      if (r.rng) {
        const [lo, hi] = r.rng, p = (q[i] - lo) / (hi - lo || 1);
        r.mark.style.left = `${Math.max(0, Math.min(1, p)) * 100}%`;
        const z = (0 - lo) / (hi - lo || 1), a = Math.min(z, p), b = Math.max(z, p);
        r.zero.style.left = `${Math.max(0, a) * 100}%`; r.zero.style.width = `${Math.max(0, Math.min(1, b) - Math.max(0, a)) * 100}%`;
        r.bar.classList.toggle('near', p < 0.05 || p > 0.95);
        r.bar.title = `在限位内的位置 ${(p * 100).toFixed(0)}%${p < 0.05 || p > 0.95 ? '（接近限位）' : ''}`;
      } else { r.mark.style.left = '50%'; r.zero.style.width = '0'; }
    });
    const root = J.root && J.root[frame];
    $('root-info').textContent = root ? `机身高度 ${root[2].toFixed(3)} m · 横滚 ${(root[3] * DEG).toFixed(1)}° · 俯仰 ${(root[4] * DEG).toFixed(1)}° · 偏航 ${(root[5] * DEG).toFixed(1)}°` : '';
  }

  // ---------------------------------------------------------------- joint chart
  document.querySelectorAll('#curve-kind button').forEach(b => b.onclick = () => {
    document.querySelectorAll('#curve-kind button').forEach(x => x.classList.toggle('selected', x === b)); kind = b.dataset.k; drawChart();
  });
  function drawChart() {
    const c = $('jchart'), [ctx, w, h] = sizeCanvas(c); ctx.clearRect(0, 0, w, h);
    if (!J || !picked.length || !J[kind] || !J[kind].length) { ctx.fillStyle = cssVar('--muted'); ctx.font = '13px system-ui'; ctx.textAlign = 'center'; ctx.fillText(J ? '在下表勾选关节' : '选择一个回放', w / 2, h / 2); $('jlegend').textContent = ''; return; }
    const scale = kind === 'torque' ? 1 : DEG, data = J[kind], n = J.n_frames;
    let lo = Infinity, hi = -Infinity;
    picked.forEach(j => { for (let f = 0; f < n; f++) { const v = data[f][j] * scale; if (v < lo) lo = v; if (v > hi) hi = v; } });
    if (lo === hi) { lo -= 1; hi += 1; }
    const pad = (hi - lo) * 0.06; lo -= pad; hi += pad;
    const L = 52, R = 12, T = 10, B = 22, X = f => L + f / (n - 1 || 1) * (w - L - R), Y = v => T + (1 - (v - lo) / (hi - lo)) * (h - T - B);
    ctx.strokeStyle = cssVar('--line'); ctx.fillStyle = cssVar('--muted'); ctx.font = '11px ui-monospace,monospace'; ctx.lineWidth = 1; ctx.textAlign = 'right';
    niceTicks(lo, hi, 5).forEach(v => { ctx.beginPath(); ctx.moveTo(L, Y(v)); ctx.lineTo(w - R, Y(v)); ctx.stroke(); ctx.fillText(+v.toPrecision(4), L - 6, Y(v) + 4); });
    ctx.textAlign = 'center'; niceTicks(0, (n - 1) / J.fps, 8).forEach(t => ctx.fillText(t + 's', X(t * J.fps), h - 5));
    const step = Math.max(1, Math.floor(n / (w - L - R)));
    picked.forEach((j, k) => {
      ctx.strokeStyle = PALETTE[k % PALETTE.length]; ctx.lineWidth = 1.6; ctx.beginPath();
      for (let f = 0; f < n; f += step) { const x = X(f), y = Y(data[f][j] * scale); f ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }
      ctx.stroke();
    });
    ctx.strokeStyle = cssVar('--red'); ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(X(frame), T); ctx.lineTo(X(frame), h - B); ctx.stroke();
    picked.forEach((j, k) => { ctx.fillStyle = PALETTE[k % PALETTE.length]; ctx.beginPath(); ctx.arc(X(frame), Y(data[frame][j] * scale), 3.5, 0, 7); ctx.fill(); });
    $('jlegend').replaceChildren(...picked.map((j, k) => { const s = node('span'); const sw = node('span', null, 'sw'); sw.style.background = PALETTE[k % PALETTE.length]; s.append(sw, `${J.joint_names[j]} ${(data[frame][j] * scale).toFixed(kind === 'torque' ? 3 : 1)}`); return s; }));
  }
  $('jchart').addEventListener('click', e => {
    if (!J) return; const r = e.target.getBoundingClientRect(), L = 52, R = 12;
    video.pause(); setFrame(Math.round((e.clientX - r.left - L) / (r.width - L - R) * (J.n_frames - 1)), true);
  });

  // ---------------------------------------------------------------- 3D skeleton (orthographic, drag to rotate)
  function drawSkeleton() {
    const c = $('skeleton'), [ctx, w, h] = sizeCanvas(c); ctx.clearRect(0, 0, w, h);
    if (!J) { ctx.fillStyle = cssVar('--muted'); ctx.font = '13px system-ui'; ctx.textAlign = 'center'; ctx.fillText('选择一个回放', w / 2, h / 2); return; }
    const nb = J.body_names.length, P = J.xpos[frame];
    const pt = b => [P[3 * b], P[3 * b + 1], P[3 * b + 2]];
    const c0 = pt(0), cy = Math.cos(view.yaw), sy = Math.sin(view.yaw), cp = Math.cos(view.pitch), sp = Math.sin(view.pitch);
    const s = Math.min(w, h) * 1.5 * view.zoom;
    const proj = ([x, y, z]) => {
      x -= c0[0]; y -= c0[1]; z -= 0.12;
      const xr = cy * x - sy * y, yr = sy * x + cy * y;          // yaw about z
      const zr = cp * z - sp * yr, depth = sp * z + cp * yr;      // pitch about the screen x axis
      return [w / 2 + xr * s, h * 0.55 - zr * s, depth];
    };
    // ground grid at z = 0, 5 cm squares around the robot
    ctx.strokeStyle = cssVar('--line-strong'); ctx.lineWidth = 1; ctx.globalAlpha = .6;
    const gx = Math.round(c0[0] / .05) * .05, gy = Math.round(c0[1] / .05) * .05;
    for (let k = -6; k <= 6; k++) {
      let a = proj([gx + k * .05, gy - .3, 0]), b = proj([gx + k * .05, gy + .3, 0]); ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
      a = proj([gx - .3, gy + k * .05, 0]); b = proj([gx + .3, gy + k * .05, 0]); ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
    }
    ctx.globalAlpha = 1;
    // world axes at the robot's feet
    const o = proj([c0[0], c0[1], 0]);
    [['x', [.06, 0, 0], '#ef4164'], ['y', [0, .06, 0], '#12b987'], ['z', [0, 0, .06], '#4d82f9']].forEach(([l, d, col]) => {
      const e = proj([c0[0] + d[0], c0[1] + d[1], d[2]]); ctx.strokeStyle = col; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(o[0], o[1]); ctx.lineTo(e[0], e[1]); ctx.stroke();
      ctx.fillStyle = col; ctx.font = '11px ui-monospace'; ctx.fillText(l, e[0] + 3, e[1] - 3);
    });
    const pts = []; for (let b = 0; b < nb; b++) pts.push(proj(pt(b)));
    // left / right by name, inherited from the parent chain for bodies like "foot_2"
    const sideOf = b => { for (let k = b; k >= 0; k = J.body_parent[k]) { const n = J.body_names[k]; if (/left|_l_|^l_/i.test(n)) return 'L'; if (/right|_r_|^r_/i.test(n)) return 'R'; } return ''; };
    const side = b => ({L: cssVar('--primary-strong'), R: '#e8a426'})[sideOf(b)] || cssVar('--text-2');
    const segs = [];
    for (let b = 0; b < nb; b++) { const p = J.body_parent[b]; if (p >= 0) segs.push([b, p, (pts[b][2] + pts[p][2]) / 2]); }
    segs.sort((a, b) => a[2] - b[2]);
    ctx.lineCap = 'round';
    segs.forEach(([b, p]) => { ctx.strokeStyle = side(b); ctx.lineWidth = 5; ctx.beginPath(); ctx.moveTo(pts[p][0], pts[p][1]); ctx.lineTo(pts[b][0], pts[b][1]); ctx.stroke(); });
    const pickedBodies = new Map(picked.map((j, k) => [J.joint_body ? J.joint_body[j] : -1, PALETTE[k % PALETTE.length]]));
    for (let b = 0; b < nb; b++) {
      const col = pickedBodies.get(b);
      ctx.fillStyle = col || cssVar('--card'); ctx.strokeStyle = col || cssVar('--text-2'); ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.arc(pts[b][0], pts[b][1], col ? 6 : 3.5, 0, 7); ctx.fill(); ctx.stroke();
    }
    ctx.fillStyle = cssVar('--muted'); ctx.font = '11px system-ui'; ctx.textAlign = 'left';
    ctx.fillText('蓝 = 左侧 · 橙 = 右侧 · 彩色圆点 = 已勾选关节', 10, h - 10);
  }
  const sk = $('skeleton'); let drag = null;
  sk.addEventListener('pointerdown', e => { drag = [e.clientX, e.clientY, view.yaw, view.pitch]; sk.setPointerCapture(e.pointerId); });
  sk.addEventListener('pointermove', e => { if (!drag) return; view.yaw = drag[2] + (e.clientX - drag[0]) * 0.01; view.pitch = Math.max(-1.4, Math.min(1.4, drag[3] + (e.clientY - drag[1]) * 0.01)); drawSkeleton(); });
  sk.addEventListener('pointerup', () => drag = null);
  sk.addEventListener('wheel', e => { e.preventDefault(); view.zoom = Math.max(.3, Math.min(5, view.zoom * (e.deltaY > 0 ? .9 : 1.1))); drawSkeleton(); }, {passive: false});
  $('skel-reset').onclick = e => { e.preventDefault(); view = {yaw: -0.7, pitch: 0.35, zoom: 1}; drawSkeleton(); };

  window.addEventListener('state', e => { window.S = e.detail; renderList(e.detail); if (!rid && e.detail.renders.length && document.getElementById('replay').classList.contains('active')) open(localStorage.getItem('mtc-render') && e.detail.renders.some(r => r.id === localStorage.getItem('mtc-render')) ? localStorage.getItem('mtc-render') : e.detail.renders[0].id); });
  window.addEventListener('tabshown', e => { if (e.detail === 'replay') { drawSkeleton(); drawChart(); } });
  window.addEventListener('resize', () => { drawSkeleton(); drawChart(); });
  window.addEventListener('themechange', () => { drawSkeleton(); drawChart(); });
})();
