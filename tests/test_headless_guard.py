import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class HeadlessGuardTests(unittest.TestCase):
    def test_browser_and_process_audit_events_fail_before_launch(self):
        # Emit audit events in an isolated interpreter; never invoke a browser.
        code = '''
import sys
sys.path.insert(0, 'scripts')
from headless_kaggle import install_guard
install_guard(require_token=False)
for event in ['webbrowser.open', 'os.startfile', 'os.system', 'subprocess.Popen']:
    try:
        sys.audit(event)
    except PermissionError:
        pass
    else:
        raise AssertionError('Launch event was not blocked: ' + event)
print('GUARD_OK')
'''
        result = subprocess.run([sys.executable, '-c', code], cwd=ROOT, capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('GUARD_OK', result.stdout)

    def test_missing_token_cannot_fall_back_to_browser_login(self):
        sys.path.insert(0, str(ROOT / 'scripts'))
        from headless_kaggle import require_saved_token
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ, {'KAGGLE_API_TOKEN': ''}):
            with self.assertRaisesRegex(RuntimeError, 'Interactive browser authentication is disabled'):
                require_saved_token(Path(temp) / 'absent-token')
