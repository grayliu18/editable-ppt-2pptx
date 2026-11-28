import threading
import sys
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import inpaint


class _NeverReadyProcess:
    def __init__(self):
        self.terminated = False
        self.killed = False

    def poll(self):
        return None

    def terminate(self):
        self.terminated = True

    def wait(self, timeout=None):
        return 0

    def kill(self):
        self.killed = True


def test_iopaint_timeout_releases_process_without_deadlock(monkeypatch):
    process = _NeverReadyProcess()
    monkeypatch.setattr(inpaint, "_iopaint_process", None)
    monkeypatch.setattr(inpaint, "IOPAINT_AUTO_START", True)
    monkeypatch.setattr(inpaint, "IOPAINT_START_TIMEOUT_SECONDS", 0.01)
    monkeypatch.setattr(inpaint, "IOPAINT_START_POLL_SECONDS", 0.001)
    monkeypatch.setattr(inpaint, "_is_iopaint_service_ready", lambda timeout=2: False)
    monkeypatch.setattr(inpaint, "_spawn_iopaint_process", lambda: process)

    result = []
    thread = threading.Thread(
        target=lambda: result.append(inpaint.ensure_iopaint_service()),
        daemon=True,
    )

    thread.start()
    thread.join(timeout=1)

    assert not thread.is_alive()
    assert result == [False]
    assert process.terminated
