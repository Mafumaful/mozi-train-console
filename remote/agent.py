#!/usr/bin/env python3
"""Remote helper for MOZI Train Console. Runs on the training host with the system python3 (stdlib only).

The console uploads this file to <workspace>/<console_dir>/agent.py and calls it over ssh, one call per question:

    agent.py status   <cfg.json>     GPU, our jobs (with parsed progress), other training processes
    agent.py catalog  <cfg.json>     motions, checkpoints, exported policies, renders
    agent.py launch   <cfg.json>     start a job described by the JSON on stdin (own process group, nohup)
    agent.py stop     <cfg.json> ID  SIGINT -> SIGTERM to that job's process group only
    agent.py log      <cfg.json> ID  last 64 KiB of the job log
    agent.py doctor   <cfg.json>     import check of the training environment (slow, on demand)
    agent.py inspect  <cfg.json> REL describe a policy's ONNX inputs / outputs / observation layout (training env)
    agent.py trash    <cfg.json>     move a run dir / file under rl/runs (or a finished job record) to the console trash
    agent.py trashls  <cfg.json>     list the trash
    agent.py restore  <cfg.json> ID  move a trash entry back where it came from
    agent.py purge    <cfg.json> [ID] permanently delete one trash entry, or all of it

Deleting is two-step on purpose: "trash" is a rename into <console_dir>/trash (instant, undoable); only "purge" frees
disk space. Anything that a live training / sim process names on its command line or holds open is refused.

It only ever signals process groups that it started itself (verified through the wrapper path in /proc/<pid>/cmdline).
Everything it writes stays under <workspace>/<console_dir>/ except the training run dirs, which follow the repo's own
rl/runs/... convention.
"""
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path

TRAIN_MARKERS = ('train_supermimic', 'rl.scripts.train', 'rl/scripts/train', 'tools/sim2sim.py', 'rl.tasks.walk.accept')
IT_RE = re.compile(r'(?:Learning iteration|SuperMimic iteration)\s+(\d+)\s*/\s*(\d+)')
REWARD_RE = re.compile(r'Mean (?:episode )?reward:\s*(-?[\d.]+(?:e[-+]?\d+)?)', re.I)
ETA_RE = re.compile(r'ETA:\s*([\d:]+)')
FPS_RE = re.compile(r'(?:Computation|Collection|total_fps)[^\n]*?(\d+)\s*steps/s', re.I)
LOSS_RE = re.compile(r'(?:Value function loss|Surrogate loss):\s*(-?[\d.]+)', re.I)


def cfg_paths(cfg):
    ws = Path(cfg['workspace'])
    rel = lambda p: Path(p) if str(p).startswith('/') else ws / p
    return ws, rel(cfg['repo']), rel(cfg.get('console_dir', 'mozi_console'))


def out(obj):
    sys.stdout.write(json.dumps(obj, ensure_ascii=False))
    sys.stdout.flush()


def alive(pid, wrapper):
    try:
        raw = Path(f'/proc/{pid}/cmdline').read_bytes()
    except OSError:
        return False
    return str(wrapper).encode() in raw


# ---------------------------------------------------------------- progress parsing (incremental, cached per job)
def parse_progress(job_dir, log):
    cache_f = job_dir / 'progress.json'
    try:
        cache = json.loads(cache_f.read_text())
    except (OSError, ValueError):
        cache = {}
    if cache.get('v') != 2:
        cache = {'v': 2, 'offset': 0, 'it': None, 'total': None, 'eta': None, 'reward': None, 'series': [], 'fps': None}
    try:
        size = log.stat().st_size
    except OSError:
        return cache
    if size < cache['offset']:
        cache.update(offset=0, series=[])
    if size > cache['offset']:
        with log.open('rb') as f:
            f.seek(cache['offset'])
            chunk = f.read(size - cache['offset'])
        # only consume whole lines so a block split mid-write is parsed next time
        cut = chunk.rfind(b'\n') + 1
        text = chunk[:cut].decode('utf-8', 'replace').replace('\r', '\n')
        cache['offset'] += cut
        cur_it = cache['it']
        for line in text.split('\n'):
            m = IT_RE.search(line)
            if m:
                cur_it, cache['total'] = int(m.group(1)), int(m.group(2))
                cache['it'] = cur_it
                continue
            m = REWARD_RE.search(line)
            if m:
                cache['reward'] = float(m.group(1))
                if cur_it is not None:
                    cache['series'].append([cur_it, cache['reward']])
                continue
            m = ETA_RE.search(line)
            if m:
                cache['eta'] = m.group(1)
                continue
            m = FPS_RE.search(line)
            if m:
                cache['fps'] = int(m.group(1))
        s = cache['series']
        if len(s) > 2000:  # keep the chart light: thin the older half
            cache['series'] = s[:len(s) // 2:2] + s[len(s) // 2:]
        tmp = cache_f.with_suffix('.tmp')
        tmp.write_text(json.dumps(cache))
        tmp.replace(cache_f)
    return cache


def metrics_series(run_dir):
    """SuperMimic writes metrics.jsonl next to its checkpoints: prefer it for the reward curve."""
    f = Path(run_dir) / 'metrics.jsonl'
    if not f.is_file():
        return None
    pts = []
    with f.open() as fp:
        for line in fp:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if 'Train/mean_reward' in r:
                pts.append([r.get('iteration'), r['Train/mean_reward']])
    if len(pts) > 1500:
        step = len(pts) // 1500 + 1
        pts = pts[::step] + [pts[-1]]
    return pts


def job_status(job_dir, with_series=True):
    meta = json.loads((job_dir / 'meta.json').read_text())
    wrapper = job_dir / 'run.sh'
    pid = None
    try:
        pid = int((job_dir / 'pid').read_text().strip())
    except (OSError, ValueError):
        pass
    code = None
    try:
        code = int((job_dir / 'exit_code').read_text().strip())
    except (OSError, ValueError):
        pass
    running = pid is not None and code is None and alive(pid, wrapper)
    if running:
        state = 'running'
    elif code is None:
        state = 'lost'          # wrapper gone without writing exit_code (host reboot, kill -9)
    elif (job_dir / 'stopped').exists():
        state = 'stopped'
    else:
        state = 'succeeded' if code == 0 else 'failed'
    log = job_dir / 'train.log'
    prog = parse_progress(job_dir, log)
    st = dict(meta, state=state, pid=pid, exit_code=code,
              it=prog['it'], total=prog['total'], eta=prog['eta'], reward=prog['reward'], fps=prog['fps'])
    try:
        st['log_mtime'] = log.stat().st_mtime
        st['log_size'] = log.stat().st_size
    except OSError:
        st['log_mtime'] = None
    try:
        st['ended'] = (job_dir / 'exit_code').stat().st_mtime
    except OSError:
        st['ended'] = None
    if with_series:
        series = metrics_series(meta['run_dir']) if meta.get('run_dir') else None
        st['series'] = series if series else prog['series'][-600:]
    if meta.get('kind') == 'render':
        st['outputs'] = sorted(p.name for p in Path(meta['out_dir']).glob('*')) if meta.get('out_dir') else []
    return st


# ---------------------------------------------------------------- commands
def cmd_status(cfg, _args):
    ws, repo, cdir = cfg_paths(cfg)
    gpu = []
    try:
        q = subprocess.run(['nvidia-smi', '--query-gpu=index,name,memory.used,memory.total,utilization.gpu,temperature.gpu',
                            '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=8)
        for line in q.stdout.strip().splitlines():
            i, name, used, total, util, temp = [x.strip() for x in line.split(',')]
            gpu.append(dict(index=int(i), name=name, mem_used=int(used), mem_total=int(total), util=int(util), temp=int(temp)))
        q = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits'],
                           capture_output=True, text=True, timeout=8)
        apps = []
        for line in q.stdout.strip().splitlines():
            pid, mem = [x.strip() for x in line.split(',')]
            try:
                owner = Path(f'/proc/{pid}').stat().st_uid
                import pwd
                owner = pwd.getpwuid(owner).pw_name
            except Exception:
                owner = None
            apps.append(dict(pid=int(pid), mem=int(mem) if mem.isdigit() else None, user=owner))
        if gpu:
            gpu[0]['apps'] = apps
    except Exception as exc:  # no GPU / driver issue: say so instead of faking zeros
        gpu = {'error': str(exc)}
    jobs = []
    our_pids = set()
    jdir = cdir / 'jobs'
    if jdir.is_dir():
        for d in sorted(jdir.iterdir(), reverse=True):
            if (d / 'meta.json').is_file():
                try:
                    s = job_status(d, with_series=True)
                except Exception as exc:
                    s = {'id': d.name, 'state': 'unknown', 'error': str(exc)}
                jobs.append(s)
                if s.get('pid'):
                    our_pids.add(s['pid'])
    # training-like processes that this console did not start (other people / other sessions): read-only listing
    others = []
    me = os.getuid()
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():
            continue
        try:
            raw = (p / 'cmdline').read_bytes()
            if not raw:
                continue
            argv = raw.rstrip(b'\0').decode(errors='replace').split('\0')
        except OSError:
            continue
        line = ' '.join(argv)
        if 'python' not in argv[0] or not any(m in line for m in TRAIN_MARKERS):
            continue
        try:
            pgid = os.getpgid(int(p.name))
        except OSError:
            pgid = None
        if pgid in our_pids:
            continue
        try:
            st = p.stat()
            etime = time.time() - st.st_mtime
        except OSError:
            etime = None
        others.append(dict(pid=int(p.name), cmd=line[:300], mine=(p.stat().st_uid == me)))
    env_python = ws / cfg.get('conda_root', 'miniconda3') / 'envs' / cfg.get('conda_env', 'mozi_train') / 'bin' / 'python'
    doctor = None
    try:
        doctor = json.loads((cdir / 'doctor.json').read_text())
    except (OSError, ValueError):
        pass
    try:
        load = os.getloadavg()
    except OSError:
        load = None
    disk = os.statvfs(str(ws))
    out(dict(ok=True, time=time.time(), host=os.uname().nodename, gpu=gpu, jobs=jobs, others=others,
             env_ready=env_python.exists(), repo_ready=(repo / 'tools' / 'sim2sim.py').is_file(), doctor=doctor,
             load=load, cpus=os.cpu_count(), disk_free_gb=round(disk.f_bavail * disk.f_frsize / 2**30, 1)))


def cmd_catalog(cfg, _args):
    ws, repo, cdir = cfg_paths(cfg)
    motions = []
    mref = repo / 'rl' / 'tasks' / 'supermimic' / 'motion_reference'
    if mref.is_dir():
        for d in sorted(mref.iterdir()):
            if (d / f'{d.name}.npz').is_file():
                motions.append(dict(name=d.name, preview=(d / f'{d.name}.mp4').is_file()))
    runs = repo / 'rl' / 'runs'
    checkpoints, policies, run_dirs = [], [], []
    if runs.is_dir():
        for root, dirs, files in os.walk(runs):
            depth = len(Path(root).relative_to(runs).parts)
            if depth >= 4:
                dirs[:] = []
            dirs[:] = [d for d in dirs if not d.startswith('.')]
            rp = Path(root)
            for f in files:
                p = rp / f
                if f.endswith('.pt'):
                    checkpoints.append(dict(path=str(p.relative_to(repo)), mtime=p.stat().st_mtime, size=p.stat().st_size))
                elif f == 'policy.json':
                    try:
                        doc = json.loads(p.read_text())
                        role = doc.get('role')
                    except (OSError, ValueError):
                        role = None
                    policies.append(dict(path=str(p.relative_to(repo)), mtime=p.stat().st_mtime, role=role))
            if depth in (1, 2) and any(f in files for f in ('metrics.jsonl', 'manifest.json', 'checkpoint.pt', 'env.yaml', 'status.json')):
                run_dirs.append(dict(path=str(rp.relative_to(repo)), mtime=rp.stat().st_mtime))
    checkpoints.sort(key=lambda x: -x['mtime'])
    policies.sort(key=lambda x: -x['mtime'])
    run_dirs.sort(key=lambda x: -x['mtime'])
    renders = []
    rdir = cdir / 'renders'
    if rdir.is_dir():
        for d in sorted(rdir.iterdir(), reverse=True):
            if (d / 'joints.json').is_file() and (d / 'video.mp4').is_file():
                renders.append(dict(id=d.name, path=str(d)))
    out(dict(ok=True, motions=motions, checkpoints=checkpoints[:200], policies=policies[:200], runs=run_dirs[:200],
             renders=renders))


def cmd_launch(cfg, _args):
    ws, repo, cdir = cfg_paths(cfg)
    spec = json.loads(sys.stdin.read())
    jid = spec['id']
    if not re.fullmatch(r'[A-Za-z0-9_.-]{6,80}', jid):
        raise SystemExit('bad job id')
    job_dir = cdir / 'jobs' / jid
    job_dir.mkdir(parents=True, exist_ok=False)
    argv = [str(a) for a in spec['argv']]
    if spec.get('run_dir'):
        spec['run_dir'] = str(repo / spec['run_dir'])
        if Path(spec['run_dir']).exists() and not spec.get('run_dir_may_exist'):
            raise SystemExit(f'run dir already exists: {spec["run_dir"]}')
    if spec.get('out_dir'):
        spec['out_dir'] = str(cdir / spec['out_dir'])
    pre = []
    env_script = cfg.get('env_script')
    if env_script:
        pre.append(f'source {shlex.quote(str(ws / env_script))}')
    conda_sh = ws / cfg.get('conda_root', 'miniconda3') / 'etc' / 'profile.d' / 'conda.sh'
    pre.append(f'source {shlex.quote(str(conda_sh))}')
    pre.append(f'conda activate {shlex.quote(cfg.get("conda_env", "mozi_train"))}')
    for k, v in (spec.get('env') or {}).items():
        if re.fullmatch(r'[A-Z_][A-Z0-9_]*', k):
            pre.append(f'export {k}={shlex.quote(str(v))}')
    script = '\n'.join([
        '#!/usr/bin/env bash',
        '# written by MOZI Train Console agent; one job = one process group',
        'set -o pipefail',
        f'cd {shlex.quote(str(repo))} || {{ echo 1 > {shlex.quote(str(job_dir / "exit_code"))}; exit 1; }}',
        *pre,
        f'printf "[console] %s start: %s\\n" "$(date -Is)" {shlex.quote(" ".join(shlex.quote(a) for a in argv))}',
        'export PYTHONUNBUFFERED=1',
        # the whole process group gets the console's signals; bash only notes them and still records the exit code
        "trap 'echo \"[console] got SIGINT\"' INT",
        "trap 'echo \"[console] got SIGTERM\"' TERM",
        ' '.join(shlex.quote(a) for a in argv),
        'code=$?',
        'echo "[console] $(date -Is) exit code $code"',
        f'echo $code > {shlex.quote(str(job_dir / "exit_code"))}',
        '',
    ])
    (job_dir / 'run.sh').write_text(script)
    meta = dict(spec, started=time.time(), host=os.uname().nodename)
    meta.pop('argv', None)
    meta['cmd'] = ' '.join(shlex.quote(a) for a in argv)
    (job_dir / 'meta.json').write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    log = open(job_dir / 'train.log', 'ab')
    p = subprocess.Popen(['bash', str(job_dir / 'run.sh')], stdout=log, stderr=subprocess.STDOUT,
                         stdin=subprocess.DEVNULL, start_new_session=True, close_fds=True)
    (job_dir / 'pid').write_text(str(p.pid))
    time.sleep(0.3)
    out(dict(ok=True, id=jid, pid=p.pid, job_dir=str(job_dir)))


def cmd_stop(cfg, args):
    ws, repo, cdir = cfg_paths(cfg)
    jid = args[0]
    if not re.fullmatch(r'[A-Za-z0-9_.-]{6,80}', jid):
        raise SystemExit('bad job id')
    job_dir = cdir / 'jobs' / jid
    pid = int((job_dir / 'pid').read_text().strip())
    if not alive(pid, job_dir / 'run.sh'):
        out(dict(ok=True, already=True))
        return
    (job_dir / 'stopped').write_text(str(time.time()))
    for sig, grace in ((signal.SIGINT, 20), (signal.SIGTERM, 10), (signal.SIGKILL, 3)):
        try:
            os.killpg(pid, sig)
        except ProcessLookupError:
            break
        t0 = time.time()
        while time.time() - t0 < grace and alive(pid, job_dir / 'run.sh'):
            time.sleep(0.3)
        if not alive(pid, job_dir / 'run.sh'):
            break
    if not (job_dir / 'exit_code').exists():
        (job_dir / 'exit_code').write_text('130')
    out(dict(ok=True, signal=sig.name))


def cmd_log(cfg, args):
    ws, repo, cdir = cfg_paths(cfg)
    jid = args[0]
    if not re.fullmatch(r'[A-Za-z0-9_.-]{6,80}', jid):
        raise SystemExit('bad job id')
    log = cdir / 'jobs' / jid / 'train.log'
    size = log.stat().st_size
    with log.open('rb') as f:
        f.seek(max(0, size - 65536))
        text = f.read().decode('utf-8', 'replace')
    # progress bars from tqdm etc. use \r: keep only the last state of each line
    text = '\n'.join(seg.split('\r')[-1] for seg in text.split('\n'))
    out(dict(ok=True, size=size, text=text))


def cmd_inspect(cfg, args):
    ws, repo, cdir = cfg_paths(cfg)
    rel = args[0] if args else ''
    if not re.fullmatch(r'rl/runs/[A-Za-z0-9_.\-/]{1,200}/policy\.json', rel) or '..' in rel:
        raise SystemExit('只能查看 rl/runs 下的 policy.json')
    if not (repo / rel).is_file():
        raise SystemExit('policy.json 不存在')
    py = ws / cfg.get('conda_root', 'miniconda3') / 'envs' / cfg.get('conda_env', 'mozi_train') / 'bin' / 'python'
    env = dict(os.environ, OMP_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='')
    p = subprocess.run([str(py), str(cdir / 'inspect_policy.py'), str(repo), rel], capture_output=True, text=True,
                       timeout=120, cwd=str(repo), env=env)
    try:
        res = json.loads(p.stdout.strip().splitlines()[-1])
    except Exception:
        raise SystemExit('解析模型失败：' + (p.stderr or p.stdout)[-600:])
    out(res)


def cmd_doctor(cfg, _args):
    ws, repo, cdir = cfg_paths(cfg)
    py = ws / cfg.get('conda_root', 'miniconda3') / 'envs' / cfg.get('conda_env', 'mozi_train') / 'bin' / 'python'
    code = ('import json,importlib;r={}\n'
            'for m in ("torch","mujoco","onnxruntime","mjlab","rsl_rl","warp"):\n'
            '  try:\n    mod=importlib.import_module(m);r[m]=getattr(mod,"__version__","ok")\n'
            '  except Exception as e:r[m]="ERR "+type(e).__name__+": "+str(e)[:120]\n'
            'try:\n import torch;r["cuda"]=torch.cuda.is_available()\nexcept Exception:r["cuda"]=None\n'
            'print(json.dumps(r))')
    env = dict(os.environ)
    for k, v in (('MUJOCO_GL', 'egl'),):
        env.setdefault(k, v)
    if not py.exists():
        res = dict(ok=False, error=f'找不到训练环境的 python：{py}', time=time.time())
    else:
        p = subprocess.run([str(py), '-c', code], capture_output=True, text=True, timeout=240, cwd=str(repo), env=env)
        try:
            res = dict(ok=p.returncode == 0, modules=json.loads(p.stdout.strip().splitlines()[-1]), time=time.time())
        except Exception:
            res = dict(ok=False, error=(p.stderr or p.stdout)[-800:], time=time.time())
    cdir.mkdir(parents=True, exist_ok=True)
    (cdir / 'doctor.json').write_text(json.dumps(res))
    out(res)


# ---------------------------------------------------------------- delete = move to trash, then purge
def _under(p, root):
    return p == root or root in p.parents


def busy_reason(target, repo, cdir):
    """Why `target` (resolved) must not be moved now, or None. Looks at every live training-like process."""
    runs = (repo / 'rl' / 'runs').resolve()
    jdir = cdir / 'jobs'
    if jdir.is_dir():  # our own running jobs: their run dir from meta.json
        for d in jdir.iterdir():
            try:
                pid = int((d / 'pid').read_text().strip())
            except (OSError, ValueError):
                continue
            if not alive(pid, d / 'run.sh'):
                continue
            if _under(d.resolve(), target) or _under(target, d.resolve()):
                return f'任务 {d.name} 还在运行'
            try:
                meta = json.loads((d / 'meta.json').read_text())
            except (OSError, ValueError):
                meta = {}
            for key in ('run_dir', 'out_dir'):
                rd = meta.get(key)
                if rd:
                    rd = Path(rd) if rd.startswith('/') else repo / rd
                    rd = rd.resolve()
                    if _under(rd, target) or _under(target, rd):
                        return f'任务 {d.name} 正在使用这个目录'
    for p in (Path('/proc').iterdir() if Path('/proc').is_dir() else ()):
        if not p.name.isdigit():
            continue
        try:
            argv = (p / 'cmdline').read_bytes().rstrip(b'\0').decode(errors='replace').split('\0')
        except OSError:
            continue
        if not argv or 'python' not in argv[0]:
            continue
        try:
            cwd = Path(os.readlink(p / 'cwd'))
        except OSError:
            cwd = repo
        for a in argv[1:]:
            for part in a.split('='):
                if '/' not in part and not part.endswith(('.pt', '.json', '.onnx')):
                    continue
                q = Path(part) if part.startswith('/') else cwd / part
                try:
                    q = q.resolve()
                except OSError:
                    continue
                if _under(q, runs) and (_under(q, target) or _under(target, q)):
                    return f'进程 {p.name} 正在使用它（{" ".join(argv)[:120]}）'
        try:  # open files (readable only for our own processes)
            for fd in (p / 'fd').iterdir():
                try:
                    f = Path(os.readlink(fd))
                except OSError:
                    continue
                if f.is_absolute() and _under(f, target):
                    return f'进程 {p.name} 打开着里面的文件 {f.name}'
        except OSError:
            pass
    return None


def _size(p):
    if p.is_file():
        return p.stat().st_size
    total = 0
    for root, _d, files in os.walk(p):
        for f in files:
            try:
                total += os.lstat(os.path.join(root, f)).st_size
            except OSError:
                pass
    return total


def cmd_trash(cfg, _args):
    ws, repo, cdir = cfg_paths(cfg)
    spec = json.loads(sys.stdin.read())
    kind = spec.get('kind')
    if kind == 'job':
        jid = spec.get('id', '')
        if not re.fullmatch(r'[A-Za-z0-9_.-]{6,80}', jid):
            raise SystemExit('bad job id')
        src = cdir / 'jobs' / jid
        if not (src / 'meta.json').is_file():
            raise SystemExit('没有这个任务')
        try:
            if alive(int((src / 'pid').read_text().strip()), src / 'run.sh'):
                raise SystemExit('任务还在运行，先停止')
        except (OSError, ValueError):
            pass
        label = f'任务记录 {jid}'
    else:
        rel = spec.get('path', '')
        if not re.fullmatch(r'rl/runs/[A-Za-z0-9_.\-/]{1,200}', rel) or '..' in rel:
            raise SystemExit('只能删除 rl/runs 下的内容')
        runs = (repo / 'rl' / 'runs').resolve()
        raw = repo / rel
        if raw.is_symlink():
            raise SystemExit('不删除符号链接')
        src = raw.resolve()
        if src == runs or runs not in src.parents:
            raise SystemExit('只能删除 rl/runs 下的内容')
        if not src.exists():
            raise SystemExit('已经不存在了')
        why = busy_reason(src, repo, cdir)
        if why:
            raise SystemExit(f'不能删除：{why}')
        label = rel
    trash = cdir / 'trash'
    trash.mkdir(parents=True, exist_ok=True)
    tid = time.strftime('%Y%m%d_%H%M%S_') + re.sub(r'[^A-Za-z0-9_.-]', '_', src.name)[:60] + '_' + os.urandom(2).hex()
    entry = trash / tid
    entry.mkdir()
    size = _size(src)
    (entry / 'info.json').write_text(json.dumps(dict(orig=str(src), label=label, kind=kind, size=size,
                                                     is_dir=src.is_dir(), trashed=time.time()), ensure_ascii=False))
    os.rename(src, entry / 'item')  # same filesystem: instant; refuses (EXDEV) instead of copying
    out(dict(ok=True, id=tid, size=size))


def cmd_trashls(cfg, _args):
    ws, repo, cdir = cfg_paths(cfg)
    items = []
    trash = cdir / 'trash'
    if trash.is_dir():
        for e in sorted(trash.iterdir(), reverse=True):
            try:
                info = json.loads((e / 'info.json').read_text())
            except (OSError, ValueError):
                continue
            items.append(dict(info, id=e.name))
    out(dict(ok=True, items=items, total=sum(i.get('size') or 0 for i in items)))


def _trash_entry(cdir, tid):
    if not re.fullmatch(r'[A-Za-z0-9_.-]{6,120}', tid or ''):
        raise SystemExit('bad trash id')
    e = cdir / 'trash' / tid
    if not (e / 'info.json').is_file():
        raise SystemExit('回收站里没有这一项')
    return e


def cmd_restore(cfg, args):
    ws, repo, cdir = cfg_paths(cfg)
    e = _trash_entry(cdir, args[0] if args else '')
    info = json.loads((e / 'info.json').read_text())
    dst = Path(info['orig'])
    if dst.exists():
        raise SystemExit(f'原位置已经有同名内容：{dst}')
    dst.parent.mkdir(parents=True, exist_ok=True)
    os.rename(e / 'item', dst)
    (e / 'info.json').unlink()
    e.rmdir()
    out(dict(ok=True, path=str(dst)))


def cmd_purge(cfg, args):
    import shutil
    ws, repo, cdir = cfg_paths(cfg)
    trash = cdir / 'trash'
    entries = [_trash_entry(cdir, args[0])] if args else ([e for e in trash.iterdir() if e.is_dir()] if trash.is_dir() else [])
    freed = 0
    for e in entries:
        try:
            freed += json.loads((e / 'info.json').read_text()).get('size') or 0
        except (OSError, ValueError):
            pass
        shutil.rmtree(e)
    out(dict(ok=True, purged=len(entries), freed=freed))


def main():
    cmd, cfg_json, *rest = sys.argv[1:]
    cfg = json.loads(cfg_json)
    fn = {'status': cmd_status, 'catalog': cmd_catalog, 'launch': cmd_launch, 'stop': cmd_stop, 'log': cmd_log,
          'doctor': cmd_doctor, 'inspect': cmd_inspect, 'trash': cmd_trash, 'trashls': cmd_trashls, 'restore': cmd_restore,
          'purge': cmd_purge}[cmd]
    try:
        fn(cfg, rest)
    except SystemExit as exc:
        if isinstance(exc.code, str):
            out(dict(ok=False, error=exc.code))
            sys.exit(0)
        raise
    except Exception as exc:
        out(dict(ok=False, error=f'{type(exc).__name__}: {exc}'))


if __name__ == '__main__':
    main()
