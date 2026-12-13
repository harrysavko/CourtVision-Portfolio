#!/usr/bin/env python3
"""CourtVision: launch local private replay or isolated public synthetic mode.

Install from the portfolio repository with its virtualenv:
    .venv/bin/python ~/Downloads/courtvision_start.py --install
Then run from the repository:
    .venv/bin/python courtvision_start.py
For synthetic-only mode: .venv/bin/python courtvision_start.py --public
No dependencies installed, existing processes killed, or research files modified.
"""
import argparse
import importlib.util
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

FOLDERS = (
    'courtvision_unified_dashboard_14_8_4',
    'courtvision_professional_dashboard_14_7_2',
    'courtvision_multi_ball_playback_14_8_2_2',
    'courtvision_footage_14_6_4_r3',
)
HOST = '127.0.0.1'
DASH_PORT, REPLAY_PORT = 8502, 8766
PROBE = FOLDERS[0] + '/courtvision_replay_18_2_4_fresh_match1_rally1.html'


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def repo_check(repo):
    require(repo.name == 'courtvision-portfolio' and (repo / 'dashboard/app.py').is_file(),
            'Run from the courtvision-portfolio repository root.')
    require(Path(sys.executable).parent == repo / '.venv/bin',
            'Use this repository’s .venv/bin/python (do not resolve its symlink).')
    for module in ('streamlit', 'uvicorn', 'starlette'):
        require(importlib.util.find_spec(module) is not None,
                f'Existing dependency unavailable: {module}. No installation attempted.')


def install(repo):
    repo_check(repo)
    target = repo / 'courtvision_start.py'
    source = Path(__file__).read_bytes()
    compile(source, str(target), 'exec')
    require(not target.exists() and not target.is_symlink(),
            'Launcher already exists; refusing to overwrite it.')
    created = False
    try:
        with target.open('xb') as out:
            created = True
            out.write(source)
        require(target.read_bytes() == source, 'Launcher readback mismatch')
    except BaseException:
        if created:
            target.unlink(missing_ok=True)
        raise
    print('PASS: launcher installed:', target)
    print('No existing files replaced; no backup needed. Running servers unchanged.')


def check_ports(ports=(DASH_PORT, REPLAY_PORT)):
    for port in ports:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind((HOST, port))
            except OSError as exc:
                raise RuntimeError(f'Port {port} is occupied/unavailable. Stop the old server manually; no process was killed.') from exc


def prepare_root(root, staging):
    # Same four historical directory mounts; do not expose the whole research root.
    for name in FOLDERS:
        path = root / name
        require(path.is_dir() and path.resolve().is_relative_to(root),
                f'Required research directory missing or outside research root: {name}')
        (staging / name).symlink_to(path, target_is_directory=True)
    require((staging / PROBE).is_file(), 'Unified replay preview missing. No server started.')


def build_replay_app(staging):
    from starlette.staticfiles import StaticFiles
    from starlette.applications import Starlette
    from starlette.routing import Mount
    allowed = tuple((staging / name).resolve() for name in FOLDERS)

    class LocalReplayFiles(StaticFiles):
        def lookup_path(self, path):
            full, stat = super().lookup_path(path)
            if stat is None or not any(Path(full).resolve().is_relative_to(base) for base in allowed):
                return '', None
            return full, stat

    return Starlette(routes=[Mount("/", app=LocalReplayFiles(
        directory=str(staging), follow_symlink=True, html=False))])


def serve(staging):
    import uvicorn
    uvicorn.run(build_replay_app(staging), host=HOST, port=REPLAY_PORT, access_log=False)


def wait_ready(url, child, *, range_probe=False, timeout=45):
    deadline = time.monotonic() + timeout
    last = 'no response'
    while time.monotonic() < deadline:
        require(child.poll() is None, f'Server exited early (status {child.returncode}): {url}')
        try:
            headers = {'Range': 'bytes=0-7'} if range_probe else {}
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=1) as response:
                if range_probe:
                    require(response.status == 206 and response.headers.get('Content-Range', '').startswith('bytes 0-7/'),
                            'Replay server did not honor byte-range requests.')
                    require(len(response.read(9)) == 8, 'Invalid byte-range response length')
                else:
                    require(response.status == 200, 'Dashboard health check failed')
                return
        except (OSError, urllib.error.URLError) as exc:
            last = str(exc)
        time.sleep(.25)
    raise RuntimeError(f'Server readiness timed out: {url} ({last})')


def cleanup(children):
    # Only processes started by this launcher; never kill by port or name.
    for child in reversed(children):
        if child.poll() is None:
            child.terminate()
    for child in reversed(children):
        try:
            child.wait(timeout=8)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()


def stop_signal(signum, frame):
    raise KeyboardInterrupt


def launch(repo):
    repo_check(repo)
    check_ports()
    research = Path(os.environ.get('COURTVISION_RESEARCH_ROOT', Path.home() / 'Downloads')).expanduser().resolve()
    env = dict(os.environ, COURTVISION_RESEARCH_ROOT=str(research), PYTHONDONTWRITEBYTECODE='1')
    signal.signal(signal.SIGTERM, stop_signal)
    children = []
    with tempfile.TemporaryDirectory(prefix='courtvision-replay-') as work:
        staging = Path(work)
        prepare_root(research, staging)
        try:
            children.append(subprocess.Popen([sys.executable, '-B', str(Path(__file__).resolve()), '--serve', str(staging)],
                                             cwd=repo, env=env, start_new_session=True))
            wait_ready(f'http://{HOST}:{REPLAY_PORT}/{PROBE}', children[0], range_probe=True)
            print('READY: local replay server (HTTP 206 byte range confirmed)', flush=True)
            children.append(subprocess.Popen([sys.executable, '-B', '-m', 'streamlit', 'run', 'dashboard/app.py',
                                              '--server.port', str(DASH_PORT), '--server.address', HOST,
                                              '--server.headless', 'true', '--browser.gatherUsageStats', 'false'],
                                             cwd=repo, env=env, start_new_session=True))
            wait_ready(f'http://{HOST}:{DASH_PORT}/_stcore/health', children[1])
            print('READY: dashboard health check passed', flush=True)
            print(f'CourtVision: http://localhost:{DASH_PORT}\nPress Control+C to stop both servers.', flush=True)
            while all(p.poll() is None for p in children):
                time.sleep(.5)
            raise RuntimeError('A server exited; stopping the other launcher-owned process.')
        except KeyboardInterrupt:
            print('\nStopping CourtVision...', flush=True)
        finally:
            cleanup(children)
            print('Launcher-owned servers stopped. Temporary replay mounts removed on exit.', flush=True)


def public_environment(empty, repo=None):
    # Override every private-data path, even when the caller exported one.
    env = {k: v for k, v in os.environ.items()
           if not k.startswith('COURTVISION_') and k != 'PYTHONPATH'}
    env.update(COURTVISION_LOCAL_DATA_DIR=str(empty / 'local'),
               COURTVISION_RESEARCH_DIR=str(
                   Path(repo) / 'research_results'
                   if repo is not None else empty / 'research'
               ),
               COURTVISION_RESEARCH_ROOT=str(empty / 'replay'),
               PYTHONDONTWRITEBYTECODE='1',
               STREAMLIT_BROWSER_GATHER_USAGE_STATS='false')
    return env


def launch_public(repo):
    # Works in a public checkout with any directory name. No replay server.
    require((repo / 'dashboard/app.py').is_file() and
            (repo / 'public_sample').is_dir() and
            (repo / 'public_expected_output').is_dir(),
            'Run from a CourtVision checkout with the public sample and expected output.')
    require(importlib.util.find_spec('streamlit') is not None,
            'Existing Streamlit dependency unavailable; no installation attempted.')
    check_ports((DASH_PORT,))
    signal.signal(signal.SIGTERM, stop_signal)
    children = []
    with tempfile.TemporaryDirectory(prefix='courtvision-public-') as work:
        empty = Path(work)
        env = public_environment(empty, repo)
        try:
            children.append(subprocess.Popen([sys.executable, '-B', '-m', 'streamlit', 'run', 'dashboard/app.py',
                                              '--server.port', str(DASH_PORT), '--server.address', HOST,
                                              '--server.headless', 'true', '--browser.gatherUsageStats', 'false'],
                                             cwd=repo, env=env, start_new_session=True))
            wait_ready(f'http://{HOST}:{DASH_PORT}/_stcore/health', children[0])
            print('READY: public dashboard with synthetic data and aggregate research; private data roots isolated; no replay server started.', flush=True)
            print(f'CourtVision: http://localhost:{DASH_PORT}\nPress Control+C to stop.', flush=True)
            while children[0].poll() is None:
                time.sleep(.5)
            raise RuntimeError('Public dashboard exited.')
        except KeyboardInterrupt:
            print('\nStopping CourtVision public mode...', flush=True)
        finally:
            cleanup(children)
            print('Launcher-owned dashboard stopped. Temporary public roots removed on exit.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--install', action='store_true')
    group.add_argument('--public', action='store_true', help='Launch synthetic analytics and aggregate research; no private replay server.')
    group.add_argument('--serve', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.serve is not None:
        serve(args.serve)
    elif args.install:
        install(Path.cwd().resolve())
    elif args.public:
        launch_public(Path.cwd().resolve())
    else:
        launch(Path.cwd().resolve())


if __name__ == '__main__':
    try:
        main()
    except (OSError, RuntimeError, ValueError) as exc:
        print('STOP:', exc, file=sys.stderr)
        sys.exit(1)
