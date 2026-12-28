# SPDX-License-Identifier: Apache-2.0

"""Stop a timed-out agent launcher and the CLI it started."""

from __future__ import annotations

import os
import signal
import subprocess
from pathlib import Path
from typing import Any


def stop_cli(process: subprocess.Popen[Any]) -> None:
    """Limit termination to the launcher we started and its descendants."""
    if os.name == "nt":
        if process.poll() is None:
            taskkill = Path(os.environ["SYSTEMROOT"]) / "System32/taskkill.exe"
            subprocess.run(  # noqa: S603 - system utility, known child pid
                [str(taskkill), "/PID", str(process.pid), "/T", "/F"],
                capture_output=True,
                check=False,
            )
            process.kill()
        return
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        process.kill()
