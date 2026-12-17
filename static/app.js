'use strict';
// Main page: polls /api/state, renders the header strip, the training form, job cards, curve, log and results tabs.
// Everything shown comes from the server on each poll; localStorage keeps only UI preferences.
const $ = id => document.getElementById(id);
const TOKEN = document.querySelector('meta[name=console-token]').content;
const node = (tag, text, cls) => { const e = document.createElement(tag); if (text != null) e.textContent = text; if (cls) e.className = cls; return e; };
const fmtTime = t => t ? new Date(t * 1000).toLocaleString('zh-CN', {hour12: false, month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit'}) : '—';
const fmtAgo = s => s == null ? '—' : s < 60 ? `${Math.round(s)} 秒前` : s < 3600 ? `${Math.round(s / 60)} 分钟前` : `${(s / 3600).toFixed(1)} 小时前`;
const fmtBytes = b => b == null ? '—' : b < 1024 ** 2 ? `${(b / 1024).toFixed(0)} KB` : b < 1024 ** 3 ? `${(b / 1024 ** 2).toFixed(1)} MB` : `${(b / 1024 ** 3).toFixed(2)} GB`;
const fmtDur = s => { if (s == null) return '—'; s = Math.max(0, Math.round(s)); const h = Math.floor(s / 3600), m = Math.floor(s % 3600 / 60); return h ? `${h} 时 ${m} 分` : m ? `${m} 分 ${s % 60} 秒` : `${s} 秒`; };
const STATE_TXT = {running: '运行中', succeeded: '已完成', failed: '失败', stopped: '已停止', lost: '中断（无退出码）', unknown: '未知'};

let toastTimer;
function toast(msg, bad) {
  const t = $('toast'); t.textContent = msg; t.className = bad ? 'error' : ''; t.style.display = 'block';
  clearTimeout(toastTimer); toastTimer = setTimeout(() => t.style.display = 'none', 6000);
}
async function api(path, body) {
  const opt = body === undefined ? {} : {method: 'POST', headers: {'Content-Type': 'application/json', 'X-Console-Token': TOKEN}, body: JSON.stringify(body)};
  const r = await fetch(path, opt);
  let j = null; try { j = await r.json(); } catch (e) { /* non-JSON */ }
  if (!r.ok) throw new Error((j && j.error) || r.statusText);
  return j;
}
window.api = api; window.toast = toast; window.node = node;

// ---------------------------------------------------------------- theme, tabs, banner
$('theme-toggle').onclick = () => {
  const t = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
  document.documentElement.dataset.theme = t; localStorage.setItem('mtc-theme', t);
  window.dispatchEvent(new Event('themechange'));
};
function showTab(name) {
  document.querySelectorAll('nav button[data-tab]').forEach(b => b.classList.toggle('selected', b.dataset.tab === name));
  document.querySelectorAll('main.tab').forEach(m => m.classList.toggle('active', m.id === name));
  localStorage.setItem('mtc-tab', name);
  if (name === 'results' || name === 'infer') loadCatalog();
  window.dispatchEvent(new CustomEvent('tabshown', {detail: name}));
}
document.querySelectorAll('nav button[data-tab]').forEach(b => b.onclick = () => showTab(b.dataset.tab));
// sub-tabs: <div class="seg" data-subtabs="g"><button data-sub="x"> toggles <div class="subpane" data-pane="g:x">
function showSub(group, name) {
  const seg = document.querySelector(`[data-subtabs="${group}"]`); if (!seg) return;
  seg.querySelectorAll('button[data-sub]').forEach(b => b.classList.toggle('selected', b.dataset.sub === name));
  document.querySelectorAll(`[data-pane^="${group}:"]`).forEach(p => p.classList.toggle('active', p.dataset.pane === `${group}:${name}`));
  localStorage.setItem('mtc-sub-' + group, name);
  window.dispatchEvent(new CustomEvent('subshown', {detail: {group, name}}));
}
window.showSub = showSub;
document.querySelectorAll('[data-subtabs]').forEach(seg => {
  seg.querySelectorAll('button[data-sub]').forEach(b => b.onclick = () => showSub(seg.dataset.subtabs, b.dataset.sub));
  const saved = localStorage.getItem('mtc-sub-' + seg.dataset.subtabs); if (saved && seg.querySelector(`[data-sub="${saved}"]`)) showSub(seg.dataset.subtabs, saved);
});
document.addEventListener('keydown', e => {
  if (/INPUT|SELECT|TEXTAREA/.test(e.target.tagName) || e.metaKey || e.ctrlKey || e.altKey) return;
  const t = {'1': 'train', '2': 'results', '3': 'replay', '4': 'infer', '5': 'server'}[e.key]; if (t) showTab(t);
});

// ---------------------------------------------------------------- state polling
let S = null, catalog = null, selJob = localStorage.getItem('mtc-job') || null;
async function poll() {
  try {
    S = await api('/api/state');
    renderState(S);
  } catch (e) {
    $('conn').className = 'badge off'; $('conn').textContent = '后台无响应';
  }
  const busy = S && ((S.remote && S.remote.jobs || []).some(j => j.state === 'running') || S.local_jobs.some(j => j.state === 'running'));
  setTimeout(poll, document.hidden ? 5000 : busy ? 1500 : 3000);
}

function chip(text, cls, title) { const c = node('span', null, 'hw-chip ' + (cls || '')); c.append(node('b', text)); if (title) c.title = title; return c; }

function renderState(s) {
  const r = s.remote, age = s.remote_at ? s.now - s.remote_at : null;
  document.querySelector('.brand').title = `MOZI 训练后台 · 远端 ${s.host} : ${s.repo}`;
  const conn = $('conn');
  if (r && !s.remote_error) { conn.className = 'badge ok'; conn.textContent = `已连接 ${r.host}`; }
  else if (r) { conn.className = 'badge off'; conn.textContent = `连接失败 · 显示 ${fmtAgo(age)}的旧值`; conn.title = s.remote_error; }
  else { conn.className = 'badge' + (s.remote_error ? ' off' : ''); conn.textContent = s.remote_error ? '连接失败' : '连接中'; conn.title = s.remote_error || ''; }
  if (s.remote_error && !r) $('jobs').replaceChildren(node('div', `无法连接训练服务器：${s.remote_error}\n检查 config.toml 的 ssh_host，以及容器是否挂载了 ~/.ssh。`, 'note bad'));
  // header strip
  const hw = [];
  if (r) {
    const g = Array.isArray(r.gpu) ? r.gpu[0] : null;
    if (g) {
      const others = (g.apps || []).reduce((a, x) => a + (x.mem || 0), 0);
      const bar = node('span', null, 'hw-bar'); const i1 = node('i'); i1.style.width = `${100 * g.mem_used / g.mem_total}%`; bar.append(i1);
      const c = chip(`${g.name.replace('NVIDIA GeForce ', '')}`, '', `GPU ${g.index}：${g.name}`); hw.push(c);
      const m = node('span', null, 'hw-chip hw-load' + (g.mem_used / g.mem_total > .9 ? ' hot' : g.mem_used / g.mem_total > .7 ? ' warn' : ''));
      m.append('显存', bar, node('b', `${(g.mem_used / 1024).toFixed(1)}/${(g.mem_total / 1024).toFixed(0)} GB`));
      m.title = `GPU 上的计算进程：\n${(g.apps || []).map(a => `pid ${a.pid} · ${a.user || '?'} · ${a.mem} MiB`).join('\n') || '无'}`;
      hw.push(m, chip(`利用率 ${g.util}%`, 'hw-load'), chip(`${g.temp}°C`, 'hw-load', 'GPU 温度'));
    } else hw.push(chip('GPU 未知', 'off', r.gpu && r.gpu.error));
    hw.push(node('span', null, 'hw-sep'));
    if (r.load) hw.push(chip(`负载 ${r.load[0].toFixed(1)}/${r.cpus}`, 'hw-load', '1 分钟平均负载 / CPU 核数'));
    hw.push(chip(`磁盘余 ${r.disk_free_gb} GB`, 'hw-load' + (r.disk_free_gb < 20 ? ' warn' : ''), '工作区所在分区剩余空间'));
    hw.push(chip(r.env_ready ? '训练环境' : '无训练环境', r.env_ready ? 'on' : 'off', r.env_ready ? 'conda 环境已存在（具体可用性看「环境检查」）' : 'config.toml 里的 conda_env 不存在'));
    hw.push(chip(r.repo_ready ? 'mozi_rl' : '无 mozi_rl', r.repo_ready ? 'on' : 'off', s.repo));
    hw.push(chip(`更新于 ${fmtAgo(age)}`, 'hw-load' + (age > 30 ? ' warn' : '')));
  }
  $('hw').replaceChildren(...hw);
  renderEnv(r);
  renderJobs(s);
  renderOthers(r);
  renderServer(s);
  renderVram(r);
  renderLocal(s);
  window.dispatchEvent(new CustomEvent('state', {detail: s}));
}

function renderEnv(r) {
  const box = $('env-box');
  if (!r) { box.textContent = '—'; return; }
  const d = r.doctor;
  if (!d) { box.replaceChildren(node('div', r.env_ready ? 'conda 环境存在，还没做过 import 检查。' : '找不到 conda 环境。', 'note' + (r.env_ready ? '' : ' bad'))); return; }
  if (!d.ok && d.error) { box.replaceChildren(node('div', `检查失败（${fmtTime(d.time)}）：${d.error}`, 'note bad')); return; }
  const lines = Object.entries(d.modules || {}).map(([k, v]) => `${String(v).startsWith('ERR') ? '✗' : '✓'} ${k}  ${v}`);
  const bad = lines.some(l => l.startsWith('✗'));
  box.replaceChildren(node('div', `${fmtTime(d.time)} 检查：\n${lines.join('\n')}`, 'note ' + (bad ? 'warn' : 'ok')));
}

function renderServer(s) {
  const r = s.remote, g = r && Array.isArray(r.gpu) ? r.gpu[0] : null, box = $('gpu-box');
  if (!r) { box.replaceChildren(node('div', s.remote_error || '—', 'note bad')); return; }
  if (!g) { box.replaceChildren(node('div', 'GPU 信息不可用：' + ((r.gpu && r.gpu.error) || '—'), 'note warn')); }
  else {
    const stat = (k, v) => { const d = node('div', null, 'stat'); d.append(node('small', k), node('b', v)); return d; };
    const big = node('div', null, 'gpu-big');
    big.append(stat('型号', g.name.replace('NVIDIA GeForce ', '')), stat('显存', `${(g.mem_used / 1024).toFixed(1)} / ${(g.mem_total / 1024).toFixed(0)} GB`), stat('利用率', g.util + '%'), stat('温度', g.temp + '°C'));
    const mem = node('div'); progress.set(mem, {value: g.mem_used / g.mem_total, label: `剩余 ${((g.mem_total - g.mem_used) / 1024).toFixed(1)} GB`, tone: g.mem_used / g.mem_total > .9 ? 'bad' : 'ok'});
    const ours = new Set((r.jobs || []).filter(j => j.state === 'running').map(j => j.pid));
    const t = node('table', null, 'dense'); t.innerHTML = '<thead><tr><th>PID</th><th>用户</th><th class="num">显存 MiB</th><th>说明</th></tr></thead>';
    const tb = node('tbody');
    (g.apps || []).forEach(a => { const tr = node('tr'); tr.append(node('td', a.pid, 'mono'), node('td', a.user || '?'), node('td', a.mem ?? '—', 'num mono'), node('td', ours.has(a.pid) ? '本后台的任务' : (r.others || []).some(o => o.pid === a.pid) ? '其他训练进程' : '其他进程（不会被动）')); tb.append(tr); });
    if (!(g.apps || []).length) tb.innerHTML = '<tr><td colspan="4" class="muted">没有 GPU 计算进程</td></tr>';
    t.append(tb); box.replaceChildren(big, mem, node('h3', 'GPU 上的进程'), t);
  }
  const info = $('server-info'), kv = [['主机', r.host], ['ssh', s.host], ['mozi_rl', s.repo], ['CPU', r.load ? `负载 ${r.load.map(x => x.toFixed(1)).join(' / ')} · ${r.cpus} 核` : '—'], ['磁盘剩余', r.disk_free_gb + ' GB'], ['更新于', fmtAgo(s.now - s.remote_at)]];
  info.replaceChildren(...kv.flatMap(([k, v]) => [node('dt', k), node('dd', v)]));
}

function renderOthers(r) {
  const el = $('others');
  if (!r) return el.replaceChildren(node('div', '—', 'empty'));
  if (!r.others.length) return el.replaceChildren(node('div', '没有发现其他训练进程', 'empty'));
  el.replaceChildren(...r.others.map(o => { const d = node('div', null, 'jobcard'); d.style.cursor = 'default'; d.append(node('code', `pid ${o.pid}  ${o.cmd}`)); return d; }));
}

function renderVram(r) {
  const g = r && Array.isArray(r.gpu) ? r.gpu[0] : null, el = $('vram-note');
  if (!g) return el.replaceChildren();
  const free = (g.mem_total - g.mem_used) / 1024, need = S.defaults.training.min_free_vram_gb;
  const dry = currentTask() === 'supermimic' ? $('dry-run').checked : $('config-only').checked;
  el.replaceChildren(free < need && !dry ? node('div', `GPU 剩余显存 ${free.toFixed(1)} GB，低于 ${need} GB。可以调小并行环境数；GPU 上其他进程不会被动。`, 'note warn') : node('small', `GPU 剩余显存约 ${free.toFixed(1)} GB`));
}

// ---------------------------------------------------------------- jobs
function renderJobs(s) {
  const r = s.remote; if (!r) return;
  const jobs = r.jobs;
  $('jobs-age').textContent = `共 ${jobs.length} 个`;
  if (!jobs.length) { $('jobs').replaceChildren(node('div', '还没有任务。左侧选好模型和步数后点「开始训练」。', 'empty')); return; }
  if (!selJob || !jobs.find(j => j.id === selJob)) selJob = jobs[0].id;
  $('jobs').replaceChildren(...jobs.map(j => jobCard(j, s.now)));
  const sel = jobs.find(j => j.id === selJob);
  renderDetail(sel, s.now);
  drawCurve(sel);
  if (sel && sel.id !== logJob) { logJob = sel.id; loadLog(); }
  else if (sel && sel.state === 'running' && $('log-follow').checked && Date.now() - logAt > 4000) loadLog();
}

function jobCard(j, now) {
  const d = node('div', null, 'jobcard' + (j.id === selJob ? ' sel' : ''));
  const top = node('div', null, 'top');
  top.append(node('b', j.title || j.id), node('span', STATE_TXT[j.state] || j.state, 'pill ' + j.state));
  d.append(top);
  const facts = node('div', null, 'facts');
  const f = (k, v) => { const sp = node('span', k + ' '); sp.append(node('b', v)); facts.append(sp); };
  f('开始', fmtTime(j.started));
  if (j.state === 'running') f('已运行', fmtDur(now - j.started)); else if (j.ended) f('用时', fmtDur(j.ended - j.started));
  if (j.it != null) f('轮次', `${j.it + 1} / ${j.total}`);
  if (j.reward != null) f('平均奖励', j.reward.toFixed(3));
  if (j.eta && j.state === 'running') f('预计剩余', j.eta);
  if (j.state === 'running' && j.log_mtime) f('日志更新', fmtAgo(now - j.log_mtime));
  if (j.exit_code != null && j.state !== 'succeeded') f('退出码', String(j.exit_code));
  d.append(facts);
  if (j.kind === 'train' || j.it != null) {
    const host = node('div');
    if (j.it != null && j.total) progress.set(host, {value: (j.it + 1) / j.total, label: `第 ${j.it + 1}/${j.total} 轮`, tone: j.state === 'running' ? '' : j.state === 'succeeded' ? 'ok' : 'bad'});
    else if (j.state === 'running') progress.set(host, {value: null, label: '启动中（编译 / 建环境）…'});
    d.append(host);
  } else if (j.state === 'running') { const host = node('div'); progress.set(host, {value: null, label: j.kind === 'render' ? '渲染中…' : '运行中…'}); d.append(host); }
  if (j.run_dir) { const p = node('div', null, 'facts path'); const c = node('code', j.run_dir.includes('rl/runs/') ? j.run_dir.slice(j.run_dir.indexOf('rl/runs/')) : j.run_dir); c.title = j.run_dir; p.append(c); d.append(p); }
  const acts = node('div', null, 'acts');
  if (j.state === 'running') {
    const b = node('button', '■ 停止', 'warn'); b.title = '向该任务的进程组发 SIGINT（20 秒后 SIGTERM）；只影响这个任务';
    b.onclick = e => { e.stopPropagation(); stopJob(j); }; acts.append(b);
  }
  if (j.run_dir && j.state !== 'running' && j.kind !== 'render') {
    const b = node('button', '⬇ 拉取结果'); b.onclick = e => { e.stopPropagation(); pullRun(j.run_dir.slice(j.run_dir.indexOf('rl/runs/'))); }; acts.append(b);
  }
  if (j.kind === 'render' && j.state === 'succeeded') {
    const b = node('button', '▶ 打开回放'); b.onclick = e => { e.stopPropagation(); showTab('replay'); window.openRender && window.openRender(j.id); }; acts.append(b);
  }
  if (j.state !== 'running' && j.state !== 'starting') {
    const b = node('button', '移除', 'bad'); b.title = '把这条任务记录（日志、进度）移到远端回收站；不删除训练结果目录';
    b.onclick = e => { e.stopPropagation(); forgetJob(j); }; acts.append(b);
  }
  if (acts.childElementCount) d.append(acts);
  d.onclick = () => { selJob = j.id; localStorage.setItem('mtc-job', j.id); renderJobs(S); };
  return d;
}

function renderDetail(j, now) {
  $('detail-title').textContent = j ? j.title : '任务详情';
  const st = $('detail-stats');
  if (!j) { st.replaceChildren(); $('detail-info').replaceChildren(); return; }
  const stat = (k, v, cls) => { const d = node('div', null, 'stat'); d.append(node('small', k), node('b', v, cls)); return d; };
  st.replaceChildren(
    stat('状态', STATE_TXT[j.state] || j.state),
    stat('轮次', j.it != null ? `${j.it + 1} / ${j.total}` : '—'),
    stat('平均奖励', j.reward != null ? j.reward.toFixed(3) : '—'),
    stat(j.state === 'running' ? '已运行' : '用时', fmtDur((j.state === 'running' ? now : (j.ended || now)) - j.started)),
    stat('预计剩余', j.state === 'running' && j.eta ? j.eta : '—'),
    stat('日志', j.log_size != null ? fmtBytes(j.log_size) : '—'));
  const kv = [['任务 ID', j.id], ['类型', j.kind], ['开始', fmtTime(j.started)], ['结束', fmtTime(j.ended)], ['退出码', j.exit_code ?? '—'], ['PID', j.pid ?? '—'], ['运行目录', j.run_dir || j.out_dir || '—'], ['命令', j.cmd || '—']];
  Object.entries(j.params || {}).forEach(([k, v]) => { if (v !== null && v !== undefined && v !== '' && v !== false) kv.push(['参数 · ' + k, typeof v === 'object' ? JSON.stringify(v) : String(v)]); });
  $('detail-info').replaceChildren(...kv.flatMap(([k, v]) => { const dd = node('dd'); dd.append(k === '命令' || k === '运行目录' ? node('code', v) : String(v)); return [node('dt', k), dd]; }));
}

async function stopJob(j) {
  if (!confirm(`停止「${j.title}」？\n\n会做：向这个任务的进程组发送 SIGINT，20 秒内没退出再发 SIGTERM。\n不会：影响 GPU 上其他进程或其他训练。\n已保存的 checkpoint 会保留。`)) return;
  try { await api('/api/job/stop', {id: j.id, confirm: true}); toast('已停止'); } catch (e) { toast(e.message, true); }
}

// ---------------------------------------------------------------- curve
function cssVar(n) { return getComputedStyle(document.documentElement).getPropertyValue(n).trim(); }
window.cssVar = cssVar;
function sizeCanvas(c) {
  const dpr = devicePixelRatio || 1, w = c.clientWidth, h = c.clientHeight;
  if (c.width !== Math.round(w * dpr) || c.height !== Math.round(h * dpr)) { c.width = Math.round(w * dpr); c.height = Math.round(h * dpr); }
  const ctx = c.getContext('2d'); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); return [ctx, w, h];
}
window.sizeCanvas = sizeCanvas;
function niceTicks(lo, hi, n) {
  const span = hi - lo || 1, step0 = span / n, mag = 10 ** Math.floor(Math.log10(step0));
  const step = [1, 2, 5, 10].map(x => x * mag).find(x => x >= step0);
  const out = []; for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(10)); return out;
}
window.niceTicks = niceTicks;
function drawCurve(j) {
  const c = $('curve'), [ctx, w, h] = sizeCanvas(c);
  ctx.clearRect(0, 0, w, h);
  const pts = (j && j.series) || [];

  if (pts.length < 2) {
    ctx.fillStyle = cssVar('--muted'); ctx.font = '13px system-ui'; ctx.textAlign = 'center';
    ctx.fillText(j ? (j.kind === 'train' ? '还没有奖励数据（训练刚开始或日志里没有 reward 行）' : '这个任务没有训练曲线') : '—', w / 2, h / 2);
    $('curve-legend').textContent = ''; return;
  }
  const xs = pts.map(p => p[0]), ys = pts.map(p => p[1]);
  const x0 = Math.min(...xs), x1 = Math.max(...xs); let y0 = Math.min(...ys), y1 = Math.max(...ys); if (y0 === y1) { y0 -= 1; y1 += 1; }
  const L = 52, R = 12, T = 10, B = 24, X = x => L + (x - x0) / (x1 - x0 || 1) * (w - L - R), Y = y => T + (1 - (y - y0) / (y1 - y0)) * (h - T - B);
  ctx.strokeStyle = cssVar('--line'); ctx.fillStyle = cssVar('--muted'); ctx.font = '11px ui-monospace,monospace'; ctx.lineWidth = 1;
  ctx.textAlign = 'right'; niceTicks(y0, y1, 4).forEach(v => { ctx.beginPath(); ctx.moveTo(L, Y(v)); ctx.lineTo(w - R, Y(v)); ctx.stroke(); ctx.fillText(+v.toPrecision(4), L - 6, Y(v) + 4); });
  ctx.textAlign = 'center'; niceTicks(x0, x1, 6).forEach(v => ctx.fillText(v, X(v), h - 6));
  ctx.strokeStyle = cssVar('--primary-strong'); ctx.lineWidth = 2; ctx.beginPath();
  pts.forEach((p, i) => i ? ctx.lineTo(X(p[0]), Y(p[1])) : ctx.moveTo(X(p[0]), Y(p[1]))); ctx.stroke();
  $('curve-legend').textContent = `横轴：训练轮次 · 纵轴：平均奖励 · 最新 ${ys[ys.length - 1].toFixed(3)} · 最高 ${Math.max(...ys).toFixed(3)}`;
}
window.addEventListener('themechange', () => S && renderJobs(S));
window.addEventListener('subshown', e => { if (e.detail.group === 'detail' && S) { if (e.detail.name === 'log') loadLog(); renderJobs(S); } });
window.addEventListener('tabshown', () => S && renderJobs(S));
window.addEventListener('resize', () => S && renderJobs(S));

// ---------------------------------------------------------------- log
let logJob = null, logAt = 0;
async function loadLog() {
  if (!logJob) return;
  logAt = Date.now();
  const id = logJob;
  try {
    const r = await api(`/api/job/${encodeURIComponent(id)}/log`);
    if (id !== logJob) return;
    const pre = $('log'), atBottom = pre.scrollHeight - pre.scrollTop - pre.clientHeight < 40;
    pre.textContent = r.text || '（空）';
    $('log-title').textContent = `${id} · ${fmtBytes(r.size)}${r.size > 65536 ? ' · 只显示最后 64 KB' : ''}`;
    if (atBottom) pre.scrollTop = pre.scrollHeight;
  } catch (e) { $('log-title').textContent = `日志读取失败：${e.message}`; }
}
$('log-refresh').onclick = loadLog;

// ---------------------------------------------------------------- training form
function currentTask() { return document.querySelector('#task-seg .selected').dataset.task; }
document.querySelectorAll('#task-seg button').forEach(b => b.onclick = () => {
  document.querySelectorAll('#task-seg button').forEach(x => x.classList.toggle('selected', x === b));
  localStorage.setItem('mtc-task', b.dataset.task); applyTask(true);
});
function applyTask(resetNums) {
  const t = currentTask(), d = S ? S.defaults.training : null;
  $('f-supermimic').classList.toggle('hidden', t !== 'supermimic'); $('f-walk').classList.toggle('hidden', t !== 'walk'); $('seed-wrap').classList.toggle('hidden', t !== 'walk');
  if (d && (resetNums || !$('iterations').value)) {
    $('iterations').value = t === 'walk' ? d.walk_iterations : d.supermimic_iterations;
    $('num-envs').value = t === 'walk' ? d.walk_num_envs : d.supermimic_num_envs;
    $('save-interval').value = d.save_interval;
  }
  preview();
}
function formBody() {
  const t = currentTask(), b = {task: t, iterations: +$('iterations').value, num_envs: +$('num-envs').value, save_interval: +$('save-interval').value};
  if (t === 'supermimic') Object.assign(b, {motion: $('motion').value, resume: $('sm-resume').value, cyclic: $('cyclic').checked, dry_run: $('dry-run').checked});
  else Object.assign(b, {resume: $('walk-resume').value, fresh_optimizer: $('fresh-opt').checked, config_only: $('config-only').checked, seed: +$('seed').value});
  return b;
}
function preview() {
  const b = formBody(), ts = '<时间戳>';
  let cmd;
  if (b.task === 'supermimic') cmd = `python tools/train_supermimic.py --motion_name ${b.motion || '?'} --run-dir rl/runs/${b.motion || '?'}/${ts} --iterations ${b.iterations} --num-envs ${b.num_envs} --save-interval ${b.save_interval}${b.cyclic ? '' : ' --no-cyclic'}${b.resume ? ' --resume ' + b.resume : ''}${b.dry_run ? ' --dry-run' : ''}`;
  else cmd = `python -m rl.scripts.train --task walk --train --run-dir rl/runs/walk_${ts} --iterations ${b.iterations} --num-envs ${b.num_envs} --save-interval ${b.save_interval} --seed ${b.seed}${b.resume ? ' --resume ' + b.resume : ''}${b.resume && b.fresh_optimizer ? ' --fresh-optimizer' : ''}${b.config_only ? ' --config-only' : ''}`;
  $('cmd-preview').textContent = `cd ${S ? S.repo : '<repo>'}\nconda activate <env>\n${cmd}`;
  if (S) renderVram(S.remote);
}
['iterations', 'num-envs', 'save-interval', 'motion', 'sm-resume', 'cyclic', 'dry-run', 'walk-resume', 'fresh-opt', 'config-only', 'seed'].forEach(id => $(id).addEventListener('input', preview));
$('launch').onclick = async () => {
  const b = formBody();
  const what = b.task === 'supermimic' ? `SuperMimic 动作「${b.motion}」` : `Walk ${b.resume ? '续训（' + b.resume + '）' : '从零训练'}`;
  if (!confirm(`在 ${S.host} 上开始训练？\n\n${what}\n训练 ${b.iterations} 轮 · ${b.num_envs} 个并行环境 · 每 ${b.save_interval} 轮保存\n\n会做：在远端以独立进程组后台运行，输出写到新的 rl/runs/… 目录。\n不会：停止或影响正在运行的其他训练 / GPU 上的其他进程。`)) return;
  $('launch').disabled = true;
  try { const r = await api('/api/train/launch', Object.assign(b, {confirm: true})); selJob = r.id; localStorage.setItem('mtc-job', r.id); toast(`已启动 ${r.id}`); }
  catch (e) { toast(e.message, true); }
  finally { $('launch').disabled = false; }
};
$('doctor').onclick = async () => {
  $('doctor').disabled = true; const host = $('env-box'); progress.set(host, {value: null, label: '正在远端 import 检查…'});
  try { await progress.track(api('/api/doctor', {}), '检查训练环境'); await api('/api/refresh', {}); } catch (e) { toast(e.message, true); }
  finally { $('doctor').disabled = false; }
};
$('refresh').onclick = async () => { try { await api('/api/refresh', {}); toast('已刷新'); } catch (e) { toast(e.message, true); } };

// ---------------------------------------------------------------- catalog / results tab
function fill(sel, items, keep, empty) {
  const v = sel.value || keep; sel.replaceChildren();
  if (empty) sel.append(new Option(empty, ''));
  items.forEach(([val, txt]) => sel.append(new Option(txt, val)));
  if ([...sel.options].some(o => o.value === v)) sel.value = v;
}
async function loadCatalog(refresh) {
  try { catalog = await api('/api/catalog' + (refresh ? '?refresh=1' : '')); } catch (e) { toast('读取远端列表失败：' + e.message, true); return; }
  const c = catalog;
  fill($('motion'), c.motions.map(m => [m.name, m.name]), localStorage.getItem('mtc-motion'));
  fill($('sm-resume'), c.runs.filter(r => !r.path.startsWith('rl/runs/walk')).map(r => [r.path, r.path.replace('rl/runs/', '')]), '', '— 从头训练 —');
  fill($('walk-resume'), c.checkpoints.map(k => [k.path, `${k.path.replace('rl/runs/', '')} · ${fmtTime(k.mtime)}`]), '', '— 从零训练（默认 25000 轮课程）—');
  renderCatalog(c); preview();
  window.dispatchEvent(new CustomEvent('catalog'));
}
window.catalogData = () => catalog;
$('motion').addEventListener('change', () => localStorage.setItem('mtc-motion', $('motion').value));
$('cat-refresh').onclick = () => progress.track(loadCatalog(true), '刷新远端列表');

function rowBtn(text, fn, title, cls) { const b = node('button', text, 'small' + (cls ? ' ' + cls : '')); if (title) b.title = title; b.onclick = fn; const td = node('td'); td.append(b); return td; }
function rowBtns(...btns) { const td = node('td', null, 'acts-cell'); btns.forEach(b => td.append(b.firstChild)); return td; }
const delBtn = (path, what) => rowBtn('🗑', () => removeRemote(path, what), `删除：移到远端回收站（可恢复），在「回收站」里清空后才释放磁盘`, 'bad');
async function removeRemote(path, what) {
  if (!confirm(`删除 ${what}？\n\n${path}\n\n会移到远端回收站（<console_dir>/trash），可以在「结果 · 回收站」里恢复；清空回收站后才真正删除、释放磁盘。\n正在被训练 / 仿真进程使用的内容会拒绝删除。`)) return;
  try { const r = await api('/api/remote/delete', {path, confirm: true}); toast(`已移到回收站（${fmtBytes(r.size)}）`); await loadCatalog(true); loadTrash(); }
  catch (e) { toast(e.message, true); }
}
async function forgetJob(j) {
  if (!confirm(`移除任务记录「${j.title}」？\n\n只移走这条任务的日志和进度记录（到远端回收站，可恢复），训练结果目录不动。`)) return;
  try { await api('/api/remote/delete', {kind: 'job', id: j.id, confirm: true}); toast('已移除'); if (selJob === j.id) selJob = null; poll(); loadTrash(); }
  catch (e) { toast(e.message, true); }
}
async function loadTrash() {
  try {
    const r = await api('/api/trash/list', {});
    $('n-trash').textContent = r.items.length || '';
    $('trash-total').textContent = r.items.length ? `共 ${r.items.length} 项 · ${fmtBytes(r.total)}` : '回收站是空的';
    $('trash-purge').disabled = !r.items.length;
    $('trash').replaceChildren(...(r.items.length ? r.items.map(i => {
      const t = node('tr'), c = node('td'); c.append(node('code', i.label)); c.title = i.orig;
      t.append(c, node('td', i.kind === 'job' ? '任务记录' : i.is_dir ? '目录' : '文件'), node('td', fmtBytes(i.size), 'num'), node('td', fmtTime(i.trashed)),
        rowBtns(rowBtn('↩ 恢复', () => restoreTrash(i)), rowBtn('彻底删除', () => purgeTrash(i), '永久删除这一项，不能恢复', 'bad')));
      return t;
    }) : [Object.assign(node('tr'), {innerHTML: '<td colspan="5" class="muted">回收站是空的</td>'})]));
  } catch (e) { $('trash-total').textContent = e.message; }
}
async function restoreTrash(i) {
  try { await api('/api/trash/restore', {id: i.id}); toast('已恢复到 ' + i.label); loadTrash(); loadCatalog(true); poll(); }
  catch (e) { toast(e.message, true); }
}
async function purgeTrash(i) {
  const what = i ? `「${i.label}」（${fmtBytes(i.size)}）` : `回收站里的全部内容（${$('trash-total').textContent}）`;
  if (!confirm(`永久删除 ${what}？\n\n删除后不能恢复。`)) return;
  try { const r = await api('/api/trash/purge', i ? {id: i.id, confirm: true} : {confirm: true}); toast(`已永久删除 ${r.purged} 项，释放 ${fmtBytes(r.freed)}`); loadTrash(); }
  catch (e) { toast(e.message, true); }
}
async function deleteLocal(r) {
  if (!confirm(`删除本机的 ${r.name}？\n\n只删本机 data/results 下的副本（${fmtBytes(r.bytes)}），远端不动。删除后不能恢复。`)) return;
  try { await api('/api/result/delete', {name: r.name, confirm: true}); toast('已删除'); poll(); }
  catch (e) { toast(e.message, true); }
}
$('trash-purge').onclick = () => purgeTrash(null);
window.addEventListener('subshown', e => { if (e.detail.group === 'res' && e.detail.name === 'trash') loadTrash(); });

function renderCatalog(c) {
  $('n-policies').textContent = c.policies.length; $('n-runs').textContent = c.runs.length; $('n-ckpts').textContent = c.checkpoints.length;
  const tr = (...cells) => { const r = node('tr'); cells.forEach(x => r.append(x instanceof Node ? x : node('td', x))); return r; };
  const code = t => { const td = node('td'); td.append(node('code', t)); return td; };
  $('policies').replaceChildren(...(c.policies.length ? c.policies.map(p => tr(code(p.path.replace('rl/runs/', '')), p.role === 'playback' ? '动作播放' : p.role === 'velocity' ? '速度控制' : (p.role || '—'), fmtTime(p.mtime), rowBtns(rowBtn('🎬 生成回放', () => render(p), '在远端无头渲染视频并记录关节数据，完成后自动拉回本机'), delBtn(p.path.slice(0, p.path.lastIndexOf('/')), 'policy 所在目录')))) : [tr(node('td', '还没有导出的 policy.json（训练完成后会自动导出）'))]));
  $('runs').replaceChildren(...(c.runs.length ? c.runs.map(r => tr(code(r.path.replace('rl/runs/', '')), fmtTime(r.mtime), rowBtns(rowBtn('⬇ 拉取', () => pullRun(r.path)), delBtn(r.path, '运行目录（含其中所有 checkpoint 和 policy）')))) : [tr(node('td', '还没有训练运行目录'))]));
  $('ckpts').replaceChildren(...(c.checkpoints.length ? c.checkpoints.map(k => tr(code(k.path.replace('rl/runs/', '')), fmtBytes(k.size), fmtTime(k.mtime), rowBtns(rowBtn('📦 导出 policy', () => exportCk(k.path), 'walk checkpoint → policy.json（新目录 rl/runs/console_exports/…）'), delBtn(k.path, 'checkpoint')))) : [tr(node('td', '没有 .pt 文件'))]));
  if (S) { $('r-steps').value = $('r-steps').value || S.defaults.render.steps; $('r-cmd').placeholder = S.defaults.render.walk_command.join(' '); }
}
async function render(p) {
  const steps = +$('r-steps').value || S.defaults.render.steps;
  const cmd = ($('r-cmd').value || $('r-cmd').placeholder).trim().split(/[\s,]+/).map(Number);
  try { const r = await api('/api/render', {policy: p.path, steps, command: cmd}); toast(`已开始渲染 ${r.id}，完成后自动拉回`); selJob = r.id; showTab('train'); }
  catch (e) { toast(e.message, true); }
}
async function pullRun(path) {
  try { await api('/api/pull', {path, with_checkpoints: $('with-ckpt').checked}); toast('开始拉取，进度见「结果与导出 · 本机」'); }
  catch (e) { toast(e.message, true); }
}
async function exportCk(path) {
  if (!confirm(`把 ${path} 导出成 policy.json？\n\n会在远端新建 rl/runs/console_exports/… 目录（CPU，几秒到一分钟）。不会改动原 checkpoint。`)) return;
  try { const r = await api('/api/export', {checkpoint: path, confirm: true}); toast(`已开始导出 ${r.id}`); selJob = r.id; showTab('train'); }
  catch (e) { toast(e.message, true); }
}

function renderLocal(s) {
  const jobs = s.local_jobs;
  $('local-jobs').replaceChildren(...jobs.slice(0, 30).map(j => {
    const d = node('div', null, 'jobcard'); d.style.cursor = 'default';
    const top = node('div', null, 'top'); top.append(node('b', j.title), node('span', STATE_TXT[j.state] || j.state, 'pill ' + j.state)); d.append(top);
    const host = node('div');
    if (j.state === 'running' && j.total) progress.set(host, {value: j.bytes / j.total, label: `${fmtBytes(j.bytes)} / ${fmtBytes(j.total)}`});
    else if (j.state === 'running') progress.job(host, j);
    else progress.set(host, {value: 1, label: j.state === 'succeeded' ? `${fmtBytes(j.bytes)} → ${j.dest || ''}` : j.error, tone: j.state === 'succeeded' ? 'ok' : 'bad'});
    d.append(host); return d;
  }));
  $('n-local').textContent = s.results.length;
  if (!jobs.length) $('local-jobs').replaceChildren(node('div', '还没有拉取任务', 'empty'));
  $('local-results').replaceChildren(...(s.results.length ? s.results.map(r => { const t = node('tr'); t.append(node('td', r.name), node('td', r.files), node('td', fmtBytes(r.bytes)), node('td', r.policy.join(', ') || '—'), rowBtns(rowBtn('🗑', () => deleteLocal(r), '删除本机副本', 'bad'))); return t; }) : [Object.assign(node('tr'), {innerHTML: '<td colspan="5" class="muted">还没有拉取过结果</td>'})]));
}

// ---------------------------------------------------------------- start
(async () => {
  const t = localStorage.getItem('mtc-task'); if (t) document.querySelectorAll('#task-seg button').forEach(x => x.classList.toggle('selected', x.dataset.task === t));
  await poll();
  applyTask(true);
  loadCatalog();
  showTab(localStorage.getItem('mtc-tab') || 'train');
})();
document.addEventListener('visibilitychange', () => { if (!document.hidden && S) renderJobs(S); });
