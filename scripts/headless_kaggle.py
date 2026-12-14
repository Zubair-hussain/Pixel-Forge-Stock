"""Run token-authenticated Kaggle calls without browser or process launch fallback."""
import argparse
import atexit
import os
from pathlib import Path
import sys

BLOCKED_EVENTS = frozenset({
    'webbrowser.open', 'os.startfile', 'os.startfile/2', 'os.system',
    'subprocess.Popen', 'os.exec', 'os.posix_spawn', 'os.spawn',
})
_installed = False
_stats = {'requests': 0, 'blocked_launches': 0}


def require_saved_token(token_file=None):
    token = os.environ.get('KAGGLE_API_TOKEN', '').strip()
    if not token:
        path = Path(token_file) if token_file else Path.home() / '.kaggle/access_token'
        if path.is_file():
            token = path.read_text(encoding='utf-8').strip()
    if not token:
        raise RuntimeError('A saved API token is required. Interactive browser authentication is disabled.')
    os.environ['KAGGLE_API_TOKEN'] = token


def install_guard(request_limit=150, timeout_seconds=45, require_token=True):
    global _installed
    if _installed:
        return

    def audit(event, args):
        if event in BLOCKED_EVENTS:
            _stats['blocked_launches'] += 1
            raise PermissionError('Browser and external-process launches are disabled for this Kaggle operation.')

    # Install before importing either the SDK or requests. Never log auth headers.
    sys.addaudithook(audit)
    if require_token:
        require_saved_token()
    import requests
    original_send = requests.Session.send

    def bounded_send(session, request, **kwargs):
        _stats['requests'] += 1
        if _stats['requests'] > request_limit:
            raise RuntimeError('Kaggle request limit reached; automatic retries have been stopped.')
        if kwargs.get('timeout') is None:
            kwargs['timeout'] = (10, timeout_seconds)
        session.max_redirects = 3
        return original_send(session, request, **kwargs)

    requests.Session.send = bounded_send
    _installed = True
    atexit.register(lambda: print(
        f"Headless client: {_stats['requests']} HTTP requests; "
        f"{_stats['blocked_launches']} launch attempts blocked; no launch permitted.",
        flush=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request-limit', type=int, default=150)
    parser.add_argument('arguments', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    arguments = args.arguments
    if arguments and arguments[0] == '--':
        arguments = arguments[1:]
    if not arguments or arguments[0] == 'auth' or '--debug' in arguments:
        parser.error('Provide a non-interactive Kaggle operation; browser auth and debug headers are disabled.')
    install_guard(request_limit=args.request_limit)
    from kaggle.cli import main as kaggle_main
    sys.argv = ['kaggle', *arguments]
    kaggle_main()


if __name__ == '__main__':
    main()
