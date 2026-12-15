"""Load config.toml (see config.example.toml) into one dict with defaults filled in. The only place paths come from."""
import os
import tomllib
from pathlib import Path

DEFAULTS = {
    'remote': {'ssh_host': '', 'connect_timeout_s': 8, 'workspace': '', 'repo': 'mozi_rl', 'env_script': '',
               'conda_root': 'miniconda3', 'conda_env': 'mozi_train', 'console_dir': 'mozi_console',
               'python': 'python3'},
    'training': {'supermimic_iterations': 4000, 'supermimic_num_envs': 4096, 'walk_iterations': 3000,
                 'walk_num_envs': 4096, 'save_interval': 250, 'min_free_vram_gb': 6.0},
    'render': {'steps': 500, 'width': 640, 'height': 480, 'walk_command': [0.1, 0.0, 0.0]},
    'console': {'port': 8090, 'data_dir': '/data', 'status_interval_s': 4},
}


def load(path=None):
    path = Path(path or os.environ.get('CONSOLE_CONFIG', 'config.toml'))
    if not path.is_file():
        raise SystemExit(f'找不到配置文件 {path}：先 cp config.example.toml config.toml 并填写远端信息')
    raw = tomllib.loads(path.read_text())
    cfg = {k: dict(v, **raw.get(k, {})) for k, v in DEFAULTS.items()}
    r = cfg['remote']
    if not r['ssh_host'] or not r['workspace']:
        raise SystemExit('config.toml 里 [remote] ssh_host 和 workspace 必须填写')
    if not r['workspace'].startswith('/'):
        raise SystemExit('[remote] workspace 必须是绝对路径')
    cfg['_path'] = str(path)
    return cfg


def remote_path(cfg, p):
    """Absolute remote path for a config entry that may be relative to the workspace."""
    p = str(p)
    return p if p.startswith('/') else f"{cfg['remote']['workspace'].rstrip('/')}/{p}"


def agent_cfg(cfg):
    """The subset of the config the remote agent needs (sent with every call, so agent.py has no config of its own)."""
    r = cfg['remote']
    return {k: r[k] for k in ('workspace', 'repo', 'env_script', 'conda_root', 'conda_env', 'console_dir')}
