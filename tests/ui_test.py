"""A headless browser walk of the study page.

    python tests/ui_test.py

Skips when Playwright is not installed. The tests workflow installs Chromium on Linux.
"""
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

try:
    from playwright.sync_api import sync_playwright
except ImportError:                              # the suite still passes without the browser
    sync_playwright = None


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


class PageTests(unittest.TestCase):
    def test_new_study_steps_dem_and_ensemble(self):
        if sync_playwright is None:
            self.skipTest("playwright is not installed")
        tmp = tempfile.mkdtemp()
        port = _free_port()
        env = dict(os.environ)
        env["PYTHONUNBUFFERED"] = "1"
        proc = subprocess.Popen(
            [sys.executable, "-u", "-m", "boann_app", "--workspace", tmp, "--port", str(port),
             "--no-browser"],
            cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
        url = None
        killer = threading.Timer(20, proc.kill)
        killer.start()
        try:
            for line in proc.stdout:
                if line.startswith("Open:"):
                    url = line.split("Open:", 1)[1].strip()
                    break
            killer.cancel()
            self.assertTrue(url, "the server did not print its link")
            with sync_playwright() as p:
                browser = p.chromium.launch()
                page = browser.new_page()
                alerts = []

                def _dialog(d):
                    if d.type == "prompt":
                        d.accept("New study")
                    else:
                        alerts.append(d.message)
                        d.accept()

                page.on("dialog", _dialog)
                page.goto(url)
                page.click("#newStudy")
                page.wait_for_selector("#studyView:not([hidden])")
                labels = page.locator("#steps button").all_text_contents()
                self.assertEqual(len(labels), 7)
                self.assertIn("Terrain", labels[0])
                page.set_input_files("#demFile", os.path.join(HERE, "data", "small.asc"))
                page.wait_for_selector("#demInfo:not(:empty)")
                info = page.inner_text("#demInfo")
                self.assertIn("Coordinate system", info)
                self.assertNotIn("Cannot read", info)
                page.click("#steps button[data-step='area']")
                page.select_option("#meshKind", "quadtree")
                self.assertFalse(page.is_hidden("#meshBox"))
                page.click("#steps button[data-step='run']")
                page.check("#ensOn")
                self.assertEqual(page.input_value("#ensN"), "0.8, 1, 1.2")
                page.wait_for_function(
                    "() => document.getElementById('saveState').textContent.includes('Saved')")
                self.assertEqual(alerts, [])
                browser.close()
        finally:
            killer.cancel()
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
            if proc.stdout:
                proc.stdout.close()
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
