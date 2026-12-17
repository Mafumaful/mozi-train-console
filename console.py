"""Composition root: remote status cache, catalog, launching / stopping remote jobs, pulling results, local renders.

Remote jobs (training, export, render) live on the training host and are owned by remote/agent.py; this side only
builds their argv from validated choices and caches what the agent reports. Local jobs (pulls) run in threads here and
report step progress for the page (progress.py).
"""
import json
import re
import secrets
import shutil
import threading
import time
from pathlib import Path

import progress
from remote_host import Remote, RemoteError

NAME_RE = re.compile(r'^[A-Za-z0-9_.\-]{1,80}$')
TRASH_RE = re.compile(r'^[A-Za-z0-9_.\-]{6,120}$')
REL_RE = re.compile(r'^rl/runs/[A-Za-z0-9_.\-/]{1,200}$')


def job_id(kind):
    return f'{kind}_{time.strftime("%Y%m%d_%H%M%S")}_{secrets.token_hex(2)}'


def _int(body, key, lo, hi, default):
    v = body.get(key, default)
    try:
        v = int(v)
    except (TypeError, ValueError):
        raise ValueError(f'{key} 必须是整数')
    if not lo <= v <= hi:
        raise ValueError(f'{key} 超出范围 {lo}–{hi}')
    return v


def _float(v, lo, hi, what):
    try:
        v = float(v)
    except (TypeError, ValueError):
        raise ValueError(f'{what} 必须是数字')
    if not lo <= v <= hi:
        raise ValueError(f'{what} 超出范围 {lo}–{hi}')
    return v


class Console:
    def __init__(self, cfg, remote=None):
        self.cfg = cfg
        self.remote = remote or Remote(cfg)
        self.data = Path(cfg['console']['data_dir'])
        (self.data / 'renders').mkdir(parents=True, exist_ok=True)
        (self.data / 'results').mkdir(parents=True, exist_ok=True)
        (self.data / 'log').mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self._inspect_cache = {}
        self.status = None            # last good remote status
        self.status_at = None
        self.status_error = None
        self.catalog = None
        self.catalog_at = None
        self.local_jobs = {}          # id -> job dict (pulls)
        self.pulled = set(p.name for p in (self.data / 'renders').iterdir())
        self.last_seen = 0.0
        self._wake = threading.Event()
        threading.Thread(target=self._poll_loop, daemon=True, name='status-poller').start()

    # ---------------------------------------------------------------- status polling
    def touch(self):
        """A page asked for state: keep polling (the poller sleeps when nobody looks for 60 s)."""
        idle = time.time() - self.last_seen > 60
        self.last_seen = time.time()
        if idle:
            self._wake.set()

    def _poll_loop(self):
        while True:
            if time.time() - self.last_seen < 60 or self.status is None:
                self.refresh_status()
            interval = self.cfg['console']['status_interval_s']
            running = any(j.get('state') == 'running' for j in (self.status or {}).get('jobs', []))
            self._wake.wait(interval if running or self.status is None else interval * 2)
            self._wake.clear()

    def refresh_status(self):
        try:
            st = self.remote.agent('status', timeout=40)
            with self.lock:
                self.status, self.status_at, self.status_error = st, time.time(), None
            self._auto_pull(st)
        except Exception as exc:
            with self.lock:
                self.status_error = str(exc)
        return self.status

    def refresh_catalog(self):
        cat = self.remote.agent('catalog', timeout=60)
        with self.lock:
            self.catalog, self.catalog_at = cat, time.time()
        return cat

    def get_catalog(self, max_age=30):
        if self.catalog is None or time.time() - self.catalog_at > max_age:
            return self.refresh_catalog()
        return self.catalog

    def state(self):
        with self.lock:
            st = json.loads(json.dumps(self.status)) if self.status else None
            jobs = json.loads(json.dumps(list(self.local_jobs.values())))
        r = self.cfg['remote']
        return dict(
            remote=st, remote_at=self.status_at, remote_error=self.status_error, now=time.time(),
            host=r['ssh_host'], workspace=r['workspace'], repo=self.remote.repo,
            local_jobs=sorted(jobs, key=lambda j: -j['started'])[:20],
            renders=self.list_renders(), results=self.list_results(),
            defaults=dict(training=self.cfg['training'], render=self.cfg['render']),
        )

    # ---------------------------------------------------------------- remote jobs
    def _launch(self, spec):
        res = self.remote.agent('launch', data=json.dumps(spec), timeout=40)
        self._wake.set()
        self._history('remote_jobs', dict(spec, launched=time.time()))
        return res

    def launch_training(self, body):
        if body.get('confirm') is not True:
            raise ValueError('需要确认')
        task = body.get('task')
        tr = self.cfg['training']
        cat = self.get_catalog(max_age=5)
        stamp = time.strftime('%Y%m%d_%H%M%S')
        if task == 'supermimic':
            motion = body.get('motion')
            if motion not in {m['name'] for m in cat['motions']}:
                raise ValueError('请选择 motion_reference 里已有的动作')
            it = _int(body, 'iterations', 1, 1_000_000, tr['supermimic_iterations'])
            envs = _int(body, 'num_envs', 16, 65536, tr['supermimic_num_envs'])
            save = _int(body, 'save_interval', 1, 1_000_000, tr['save_interval'])
            run_dir = f'rl/runs/{motion}/{stamp}'
            argv = ['python', 'tools/train_supermimic.py', '--motion_name', motion, '--run-dir', run_dir,
                    '--iterations', it, '--num-envs', envs, '--save-interval', save]
            if body.get('cyclic') is False:
                argv.append('--no-cyclic')
            resume = body.get('resume') or None
            if resume:
                if resume not in {r['path'] for r in cat['runs']}:
                    raise ValueError('续训目录必须是 rl/runs 下已有的运行')
                argv += ['--resume', resume]
            if body.get('dry_run'):
                argv.append('--dry-run')
            title = f'SuperMimic · {motion}'
        elif task == 'walk':
            it = _int(body, 'iterations', 1, 1_000_000, tr['walk_iterations'])
            envs = _int(body, 'num_envs', 16, 65536, tr['walk_num_envs'])
            save = _int(body, 'save_interval', 1, 1_000_000, tr['save_interval'])
            seed = _int(body, 'seed', 0, 2**31 - 1, 42)
            run_dir = f'rl/runs/walk_{stamp}'
            argv = ['python', '-m', 'rl.scripts.train', '--task', 'walk', '--train', '--run-dir', run_dir,
                    '--iterations', it, '--num-envs', envs, '--save-interval', save, '--seed', seed]
            resume = body.get('resume') or None
            if resume:
                if resume not in {c['path'] for c in cat['checkpoints']}:
                    raise ValueError('续训 checkpoint 必须是 rl/runs 下已有的 .pt')
                argv += ['--resume', resume]
                if body.get('fresh_optimizer'):
                    argv.append('--fresh-optimizer')
            if body.get('config_only'):
                argv.append('--config-only')
            title = 'Walk · ' + ('续训 ' + Path(resume).name if resume else '从零训练')
        else:
            raise ValueError('未知任务类型')
        if body.get('device'):
            dev = str(body['device'])
            if not re.fullmatch(r'cuda:\d|cpu', dev):
                raise ValueError('device 只能是 cuda:N 或 cpu')
            if task == 'walk':
                argv += ['--device', dev]
        spec = dict(id=job_id('train'), kind='train', task=task, title=title, run_dir=run_dir,
                    params={k: body.get(k) for k in ('motion', 'iterations', 'num_envs', 'save_interval', 'seed',
                                                      'resume', 'cyclic', 'dry_run', 'config_only',
                                                      'fresh_optimizer')},
                    argv=argv)
        return self._launch(spec)

    def launch_export(self, body):
        if body.get('confirm') is not True:
            raise ValueError('需要确认')
        cat = self.get_catalog(max_age=5)
        ck = body.get('checkpoint')
        if ck not in {c['path'] for c in cat['checkpoints']}:
            raise ValueError('请选择 rl/runs 下已有的 walk checkpoint')
        stamp = time.strftime('%Y%m%d_%H%M%S')
        out = f'rl/runs/console_exports/{Path(ck).stem}_{stamp}'
        argv = ['python', '-m', 'rl.scripts.train', '--task', 'walk', '--checkpoint', ck, '--export-dir', out]
        spec = dict(id=job_id('export'), kind='export', task='walk', title=f'导出 · {Path(ck).name}', run_dir=out,
                    params={'checkpoint': ck}, argv=argv)
        return self._launch(spec)

    def launch_render(self, body):
        cat = self.get_catalog(max_age=5)
        pol = {p['path']: p for p in cat['policies']}
        policy = body.get('policy')
        if policy not in pol:
            raise ValueError('请选择 rl/runs 下已有的 policy.json')
        rc = self.cfg['render']
        steps = _int(body, 'steps', 10, 20000, rc['steps'])
        jid = job_id('render')
        argv = ['python', f'{self.remote.console_dir}/render_rollout.py', '--policy', policy,
                '--out', f'{self.remote.console_dir}/renders/{jid}', '--steps', steps,
                '--width', int(rc['width']), '--height', int(rc['height'])]
        command = None
        if pol[policy].get('role') != 'playback':
            command = body.get('command') or rc['walk_command']
            if not isinstance(command, list) or len(command) != 3:
                raise ValueError('速度指令需要 3 个数：vx vy yaw')
            command = [_float(command[0], -1, 1, 'vx'), _float(command[1], -1, 1, 'vy'),
                       _float(command[2], -3, 3, 'yaw')]
            argv += ['--command', *command]
        spec = dict(id=jid, kind='render', task='render', title=f'回放 · {policy}', out_dir=f'renders/{jid}',
                    params={'policy': policy, 'steps': steps, 'command': command}, argv=argv,
                    env={'MUJOCO_GL': 'egl'})
        return self._launch(spec)

    def stop_job(self, body):
        if body.get('confirm') is not True:
            raise ValueError('需要确认')
        jid = str(body.get('id', ''))
        if not NAME_RE.match(jid):
            raise ValueError('任务 ID 不合法')
        res = self.remote.agent('stop', jid, timeout=60)
        self._wake.set()
        return res

    def job_log(self, jid):
        if not NAME_RE.match(jid):
            raise ValueError('任务 ID 不合法')
        return self.remote.agent('log', jid, timeout=30)

    def doctor(self):
        return self.remote.agent('doctor', timeout=300)

    # ---------------------------------------------------------------- pulls (local background jobs)
    def _auto_pull(self, st):
        for j in st.get('jobs', []):
            if j.get('kind') == 'render' and j.get('state') == 'succeeded' and j['id'] not in self.pulled:
                self.pulled.add(j['id'])
                self._start_pull(f"{self.remote.console_dir}/renders/{j['id']}", self.data / 'renders',
                                 title=f"拉取回放 · {j['id']}", meta={'job': j})

    def pull_run(self, body):
        rel = str(body.get('path', ''))
        if not REL_RE.match(rel) or '..' in rel:
            raise ValueError('只能拉取 rl/runs 下的目录')
        cat = self.get_catalog(max_age=5)
        known = {r['path'] for r in cat['runs']} | {str(Path(p['path']).parent) for p in cat['policies']}
        if rel not in known:
            raise ValueError('目录不在已知运行列表里，先刷新')
        excludes = [] if body.get('with_checkpoints') else ['model_*.pt', '*.ckpt']
        dest = self.data / 'results' / rel.replace('/', '__')
        return self._start_pull(f'{self.remote.repo}/{rel}', dest.parent, title=f'拉取结果 · {rel}',
                                excludes=excludes, rename=dest.name)

    def _start_pull(self, abs_path, dest_parent, title, excludes=(), rename=None, meta=None):
        job = dict(id=job_id('pull'), kind='pull', title=title, state='running', step=None, error=None,
                   started=time.time(), ended=None, bytes=0, total=None, src=abs_path)
        progress.plan(job, ['计算大小', '传输', '完成'])
        with self.lock:
            self.local_jobs[job['id']] = job

        def setj(**kw):
            with self.lock:
                job.update(kw)
                progress.reach(job, kw.get('step'))

        def work():
            try:
                setj(step='计算大小')
                total = self.remote.size_of(abs_path, excludes)
                setj(step='传输', total=total)
                tmp = Path(dest_parent) / f'.incoming_{job["id"]}'
                self.remote.pull_tree(abs_path, tmp, excludes, on_bytes=lambda b: setj(bytes=b))
                src = tmp / abs_path.rstrip('/').rsplit('/', 1)[1]
                final = Path(dest_parent) / (rename or src.name)
                if final.exists():
                    shutil.rmtree(final)
                src.rename(final)
                shutil.rmtree(tmp, ignore_errors=True)
                if meta:
                    (final / 'console.json').write_text(json.dumps(meta, ensure_ascii=False, indent=1))
                setj(step='完成', state='succeeded', ended=time.time(), dest=str(final))
            except Exception as exc:
                setj(state='failed', error=str(exc), ended=time.time())
            self._history('pulls', job)

        threading.Thread(target=work, daemon=True).start()
        return job

    # ---------------------------------------------------------------- local files
    def list_renders(self):
        out = []
        for d in sorted((self.data / 'renders').iterdir(), reverse=True):
            if not (d / 'video.mp4').is_file() or not (d / 'joints.json').is_file():
                continue
            meta = {}
            for f in ('meta.json', 'console.json'):
                try:
                    meta.update(json.loads((d / f).read_text()))
                except (OSError, ValueError):
                    pass
            out.append(dict(id=d.name, policy=meta.get('policy'), frames=meta.get('frames'), fps=meta.get('fps'),
                            command=meta.get('command'), created=meta.get('created'), error=meta.get('error')))
        return out

    def list_results(self):
        out = []
        for d in sorted((self.data / 'results').iterdir(), key=lambda p: -p.stat().st_mtime):
            if d.is_dir() and not d.name.startswith('.'):
                files = [p for p in d.rglob('*') if p.is_file()]
                out.append(dict(name=d.name, files=len(files), bytes=sum(p.stat().st_size for p in files),
                                policy=[str(p.relative_to(d)) for p in files if p.name == 'policy.json'][:5]))
        return out[:50]

    def delete_render(self, body):
        if body.get('confirm') is not True:
            raise ValueError('需要确认')
        rid = str(body.get('id', ''))
        if not NAME_RE.match(rid):
            raise ValueError('ID 不合法')
        d = self.data / 'renders' / rid
        if not d.is_dir():
            raise ValueError('没有这个回放')
        shutil.rmtree(d)
        return {'ok': True}

    # ---------------------------------------------------------------- model inspection (inputs / outputs)
    def inspect_policy(self, body):
        rel = str(body.get('path', ''))
        if not REL_RE.match(rel) or '..' in rel or not rel.endswith('/policy.json'):
            raise ValueError('只能查看 rl/runs 下的 policy.json')
        cat = self.get_catalog(max_age=30)
        pol = next((p for p in cat['policies'] if p['path'] == rel), None)
        if not pol:
            raise ValueError('不在已知策略列表里，先刷新')
        key = (rel, pol.get('mtime'))
        with self.lock:
            hit = self._inspect_cache.get(key)
        if not hit or body.get('refresh'):
            hit = self.remote.agent('inspect', rel, timeout=180)
            with self.lock:
                self._inspect_cache[key] = hit
        return dict(hit, renders=[r['id'] for r in self.list_renders() if r.get('policy') == rel])

    # ---------------------------------------------------------------- delete (remote: trash first, purge later)
    def trash_remote(self, body):
        if body.get('confirm') is not True:
            raise ValueError('需要确认')
        if body.get('kind') == 'job':
            jid = str(body.get('id', ''))
            if not NAME_RE.match(jid):
                raise ValueError('任务 ID 不合法')
            res = self.remote.agent('trash', data=json.dumps({'kind': 'job', 'id': jid}), timeout=60)
            self._wake.set()
            return res
        rel = str(body.get('path', ''))
        if not REL_RE.match(rel) or '..' in rel or '//' in rel:
            raise ValueError('只能删除 rl/runs 下的内容')
        cat = self.get_catalog(max_age=5)
        known = ({r['path'] for r in cat['runs']} | {k['path'] for k in cat['checkpoints']} |
                 {str(Path(p['path']).parent) for p in cat['policies']})
        if rel not in known:
            raise ValueError('不在已知的运行目录 / checkpoint 列表里，先刷新')
        res = self.remote.agent('trash', data=json.dumps({'kind': 'path', 'path': rel}), timeout=120)
        self._history('deletes', {'time': time.time(), 'path': rel, 'trash_id': res.get('id'), 'size': res.get('size')})
        self.refresh_catalog()
        return res

    def trash_list(self):
        return self.remote.agent('trashls', timeout=60)

    def trash_restore(self, body):
        tid = str(body.get('id', ''))
        if not TRASH_RE.match(tid):
            raise ValueError('ID 不合法')
        res = self.remote.agent('restore', tid, timeout=60)
        self.refresh_catalog()
        self._wake.set()
        return res

    def trash_purge(self, body):
        if body.get('confirm') is not True:
            raise ValueError('需要确认')
        tid = body.get('id')
        if tid is not None and not TRASH_RE.match(str(tid)):
            raise ValueError('ID 不合法')
        res = self.remote.agent('purge', *([str(tid)] if tid else []), timeout=600)
        self._history('deletes', {'time': time.time(), 'purge': tid or 'all', 'freed': res.get('freed')})
        return res

    def delete_local_result(self, body):
        if body.get('confirm') is not True:
            raise ValueError('需要确认')
        name = str(body.get('name', ''))
        if not NAME_RE.match(name) or name.startswith('.'):
            raise ValueError('名称不合法')
        d = self.data / 'results' / name
        if not d.is_dir():
            raise ValueError('没有这个目录')
        shutil.rmtree(d)
        return {'ok': True}

    def _history(self, name, rec):
        with (self.data / 'log' / f'{name}_history.jsonl').open('a') as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + '\n')
