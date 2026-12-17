#!/usr/bin/env python3
"""MOZI Train Console HTTP server (stdlib ThreadingHTTPServer, no framework).

GET  /                         page (page token substituted into <meta name="console-token">)
GET  /static/<file>            assets
GET  /api/state                remote status cache + local jobs + local renders/results (polled by the page)
GET  /api/catalog[?refresh=1]  motions / checkpoints / policies / runs on the training host
GET  /api/job/<id>/log         tail of a remote job's log
GET  /media/renders/<id>/<f>   rendered video (Range requests) and joint data
POST /api/train/launch | /api/export | /api/render | /api/job/stop | /api/pull | /api/doctor | /api/refresh
     /api/render/delete
POSTs need the page token and a same-origin Origin; actions that start or stop remote work need {"confirm": true}.
"""
import argparse
import gzip
import json
import mimetypes
import re
import secrets
import sys
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import config as config_mod
from console import Console, NAME_RE
from remote_host import RemoteError

STATIC = Path(__file__).resolve().parent / 'static'
TOKEN = secrets.token_urlsafe(24)
QUIET = ('/api/state',)


def safe_json(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, default=str).encode()


class Handler(BaseHTTPRequestHandler):
    console: Console = None
    server_version = 'MoziTrainConsole/1'

    def log_message(self, fmt, *args):
        if not any(self.path.startswith(q) for q in QUIET) and not self.path.startswith('/static'):
            sys.stderr.write('%s %s\n' % (self.log_date_time_string(), fmt % args))

    def reply(self, code, obj=None, body=None, ctype='application/json; charset=utf-8', headers=None):
        if body is None:
            try:
                body = safe_json(obj)
            except ValueError:
                body = json.dumps(obj, ensure_ascii=False, default=str).replace('NaN', 'null').encode()
        gz = len(body) > 2048 and 'gzip' in (self.headers.get('Accept-Encoding') or '') and not ctype.startswith('video')
        if gz:
            body = gzip.compress(body, 5)
        self.send_response(code)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('X-Frame-Options', 'DENY')
        if gz:
            self.send_header('Content-Encoding', 'gzip')
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != 'HEAD':
            self.wfile.write(body)

    def fail(self, exc):
        if isinstance(exc, (ValueError, KeyError, TypeError)):
            self.reply(400, {'error': str(exc)})
        elif isinstance(exc, RemoteError):
            self.reply(502, {'error': str(exc)})
        else:
            traceback.print_exc()
            self.reply(500, {'error': f'{type(exc).__name__}: {exc}'})

    # ---------------------------------------------------------------- GET
    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        u = urlparse(self.path)
        path = u.path
        try:
            if path in ('/', '/index.html'):
                html = (STATIC / 'index.html').read_text().replace('__TOKEN__', TOKEN)
                return self.reply(200, body=html.encode(), ctype='text/html; charset=utf-8')
            if path.startswith('/static/'):
                return self.static(STATIC, path[len('/static/'):])
            if path == '/api/state':
                self.console.touch()
                return self.reply(200, self.console.state())
            if path == '/api/catalog':
                if parse_qs(u.query).get('refresh'):
                    return self.reply(200, self.console.refresh_catalog())
                return self.reply(200, self.console.get_catalog())
            m = re.fullmatch(r'/api/job/([^/]+)/log', path)
            if m:
                return self.reply(200, self.console.job_log(m.group(1)))
            m = re.fullmatch(r'/media/renders/([^/]+)/(video\.mp4|joints\.json|meta\.json|io\.f32)', path)
            if m and NAME_RE.match(m.group(1)):
                return self.media(self.console.data / 'renders' / m.group(1) / m.group(2))
            self.reply(404, {'error': '没有这个页面'})
        except Exception as exc:
            self.fail(exc)

    def static(self, root, rel):
        f = (root / rel).resolve()
        if root.resolve() not in f.parents or not f.is_file():
            return self.reply(404, {'error': 'not found'})
        ctype = mimetypes.guess_type(f.name)[0] or 'application/octet-stream'
        if ctype.startswith('text/') or ctype.endswith('javascript'):
            ctype += '; charset=utf-8'
        self.reply(200, body=f.read_bytes(), ctype=ctype)

    def media(self, f):
        if not f.is_file():
            return self.reply(404, {'error': '文件不存在'})
        size = f.stat().st_size
        ctype = {'.mp4': 'video/mp4', '.f32': 'application/octet-stream'}.get(f.suffix, 'application/json')
        rng = self.headers.get('Range')
        if ctype == 'video/mp4' and rng:
            m = re.fullmatch(r'bytes=(\d*)-(\d*)', rng.strip())
            if m:
                start = int(m.group(1)) if m.group(1) else max(0, size - int(m.group(2) or 0))
                end = int(m.group(2)) if m.group(1) and m.group(2) else size - 1
                end = min(end, size - 1)
                if start > end:
                    self.send_response(416)
                    self.send_header('Content-Range', f'bytes */{size}')
                    self.end_headers()
                    return
                with f.open('rb') as fp:
                    fp.seek(start)
                    data = fp.read(end - start + 1)
                self.send_response(206)
                self.send_header('Content-Type', ctype)
                self.send_header('Accept-Ranges', 'bytes')
                self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                if self.command != 'HEAD':
                    self.wfile.write(data)
                return
        headers = {'Accept-Ranges': 'bytes'} if ctype == 'video/mp4' else None
        self.reply(200, body=f.read_bytes(), ctype=ctype, headers=headers)

    # ---------------------------------------------------------------- POST
    def do_POST(self):
        try:
            n = int(self.headers.get('Content-Length') or 0)
            if n > 65536:
                return self.reply(413, {'error': '请求太大'})
            try:
                body = json.loads(self.rfile.read(n) or b'{}')
            except ValueError:
                return self.reply(400, {'error': '请求体必须是 JSON'})
            if not isinstance(body, dict):
                return self.reply(400, {'error': '请求体必须是 JSON 对象'})
            if not secrets.compare_digest(self.headers.get('X-Console-Token', ''), TOKEN):
                return self.reply(403, {'error': '页面已过期，请刷新'})
            origin = self.headers.get('Origin')
            if origin and urlparse(origin).netloc != self.headers.get('Host'):
                return self.reply(403, {'error': '跨站请求被拒绝'})
            c = self.console
            routes = {
                '/api/train/launch': lambda: (202, c.launch_training(body)),
                '/api/export': lambda: (202, c.launch_export(body)),
                '/api/render': lambda: (202, c.launch_render(body)),
                '/api/job/stop': lambda: (200, c.stop_job(body)),
                '/api/pull': lambda: (202, c.pull_run(body)),
                '/api/doctor': lambda: (200, c.doctor()),
                '/api/refresh': lambda: (200, {'ok': True, 'status': bool(c.refresh_status())}),
                '/api/render/delete': lambda: (200, c.delete_render(body)),
                '/api/policy/inspect': lambda: (200, c.inspect_policy(body)),
                '/api/remote/delete': lambda: (200, c.trash_remote(body)),
                '/api/trash/list': lambda: (200, c.trash_list()),
                '/api/trash/restore': lambda: (200, c.trash_restore(body)),
                '/api/trash/purge': lambda: (200, c.trash_purge(body)),
                '/api/result/delete': lambda: (200, c.delete_local_result(body)),
            }
            fn = routes.get(urlparse(self.path).path)
            if not fn:
                return self.reply(404, {'error': '没有这个接口'})
            code, res = fn()
            self.reply(code, res)
        except Exception as exc:
            self.fail(exc)


def main():
    ap = argparse.ArgumentParser(description='MOZI Train Console')
    ap.add_argument('--config', default=None)
    ap.add_argument('--host', default='0.0.0.0')
    ap.add_argument('--port', type=int, default=None)
    a = ap.parse_args()
    cfg = config_mod.load(a.config)
    Handler.console = Console(cfg)
    port = a.port or int(cfg['console']['port'])
    srv = ThreadingHTTPServer((a.host, port), Handler)
    srv.daemon_threads = True
    print(f'MOZI Train Console on http://{a.host}:{port}  ->  {cfg["remote"]["ssh_host"]}:{cfg["remote"]["workspace"]}',
          flush=True)
    srv.serve_forever()


if __name__ == '__main__':
    main()
