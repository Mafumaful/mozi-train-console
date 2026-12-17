"""The only place the console talks to the training host: ssh calls to remote/agent.py, uploads, and tar pulls.

All connections share one ssh ControlMaster socket, so a status poll costs one round trip, not a new handshake.
"""
import json
import shlex
import subprocess
import threading
from pathlib import Path

import config as config_mod

HERE = Path(__file__).resolve().parent
AGENT_FILES = ('agent.py', 'render_rollout.py', 'inspect_policy.py')


class RemoteError(RuntimeError):
    pass


class Remote:
    def __init__(self, cfg, runner=subprocess):
        self.cfg = cfg
        self.r = cfg['remote']
        self.run_mod = runner
        self.console_dir = config_mod.remote_path(cfg, self.r['console_dir'])
        self.repo = config_mod.remote_path(cfg, self.r['repo'])
        self._uploaded = False
        self._lock = threading.Lock()

    # ---------------------------------------------------------------- ssh plumbing
    def ssh_argv(self, remote_cmd):
        r = self.r
        argv = ['ssh', '-o', 'BatchMode=yes', '-o', f"ConnectTimeout={int(r['connect_timeout_s'])}",
                '-o', 'ControlMaster=auto', '-o', 'ControlPath=/tmp/mtc-%C', '-o', 'ControlPersist=180',
                '-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=3']
        if r.get('ssh_port'):
            argv += ['-p', str(int(r['ssh_port']))]
        if r.get('ssh_identity'):
            argv += ['-i', str(Path(r['ssh_identity']).expanduser())]
        return argv + [r['ssh_host'], remote_cmd]

    def ssh(self, remote_cmd, data=None, timeout=30):
        try:
            p = self.run_mod.run(self.ssh_argv(remote_cmd), input=data, capture_output=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            raise RemoteError(f'连接 {self.r["ssh_host"]} 超时（{timeout}s）')
        if p.returncode == 255:
            msg = p.stderr.decode(errors='replace').strip().splitlines()
            raise RemoteError('ssh 连接失败：' + (msg[-1] if msg else '未知原因'))
        return p.returncode, p.stdout, p.stderr

    # ---------------------------------------------------------------- agent
    def upload_agent(self, force=False):
        with self._lock:
            if self._uploaded and not force:
                return
            d = shlex.quote(self.console_dir)
            for name in AGENT_FILES:
                body = (HERE / 'remote' / name).read_bytes()
                cmd = f'mkdir -p {d} && cat > {d}/{name}.tmp && mv {d}/{name}.tmp {d}/{name}'
                code, _, err = self.ssh(cmd, data=body)
                if code:
                    raise RemoteError(f'上传 {name} 失败：{err.decode(errors="replace")[-300:]}')
            self._uploaded = True

    def agent(self, cmd, *args, data=None, timeout=30):
        self.upload_agent()
        cfg_json = json.dumps(config_mod.agent_cfg(self.cfg))
        remote = ' '.join([shlex.quote(self.r['python']), shlex.quote(f'{self.console_dir}/agent.py'), cmd,
                           shlex.quote(cfg_json), *map(shlex.quote, args)])
        code, out, err = self.ssh(remote, data=data.encode() if isinstance(data, str) else data, timeout=timeout)
        text = out.decode(errors='replace').strip()
        try:
            res = json.loads(text.splitlines()[-1]) if text else None
        except ValueError:
            res = None
        if res is None:
            if 'No such file' in err.decode(errors='replace'):
                self._uploaded = False
            raise RemoteError(f'远端 agent 无有效输出（code {code}）：{(err or out).decode(errors="replace")[-400:]}')
        if not res.get('ok', False):
            raise RemoteError(res.get('error') or '远端 agent 报错')
        return res

    # ---------------------------------------------------------------- transfers
    def size_of(self, abs_path, excludes=()):
        ex = ' '.join(f'--exclude={shlex.quote(e)}' for e in excludes)
        code, out, err = self.ssh(f'du -sb {ex} {shlex.quote(abs_path)} | cut -f1', timeout=60)
        try:
            return int(out.decode().strip().splitlines()[-1])
        except (ValueError, IndexError):
            return None

    def pull_tree(self, abs_path, dest_dir, excludes=(), on_bytes=None):
        """Stream `tar` of abs_path (its basename becomes the top folder) into dest_dir; on_bytes(total_so_far)."""
        parent, base = abs_path.rstrip('/').rsplit('/', 1)
        ex = ' '.join(f'--exclude={shlex.quote(e)}' for e in excludes)
        remote = f'tar -C {shlex.quote(parent)} {ex} -cf - {shlex.quote(base)}'
        Path(dest_dir).mkdir(parents=True, exist_ok=True)
        src = subprocess.Popen(self.ssh_argv(remote), stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        sink = subprocess.Popen(['tar', '-xf', '-', '-C', str(dest_dir)], stdin=subprocess.PIPE,
                                stderr=subprocess.PIPE)
        total = 0
        try:
            while True:
                chunk = src.stdout.read(1 << 20)
                if not chunk:
                    break
                sink.stdin.write(chunk)
                total += len(chunk)
                if on_bytes:
                    on_bytes(total)
        finally:
            sink.stdin.close()
            src.wait()
            sink.wait()
        if src.returncode or sink.returncode:
            raise RemoteError('拉取失败：' + (src.stderr.read() + sink.stderr.read()).decode(errors='replace')[-400:])
        return total
