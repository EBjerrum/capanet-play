"""Entry point: start the server, open a browser, stay out of the way.

Deliberately not a bash script. The current chessnet engine wrapper is one, which is
fine on this machine and useless on Windows -- and Windows is where this app is most
likely to end up next. Everything here is stdlib Python with no shell, no hardcoded
separators, and no assumption about where it is installed.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
import threading
import traceback
import webbrowser
from pathlib import Path

from .server import GoldenMismatch, serve

LOG = Path(tempfile.gettempdir()) / "capanet-play-error.log"


def _applescript_string(text: str) -> str:
    """AppleScript's own string literal escaping, which is just backslash and quote."""
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def report_fatal(title: str, detail: str) -> None:
    """Make a startup failure visible however the app happened to be launched.

    Three launch contexts, three ways of being seen, and the default only covers one:

    * **a terminal** -- stderr is read, and nothing more is needed;
    * **a double-clicked .exe on Windows** -- a console exists but closes the instant the
      process exits, so the message flashes past. Waiting for Enter is the fix;
    * **a double-clicked .app on macOS** -- there is no terminal at all. stderr goes
      nowhere, the icon bounces once, and the user is told nothing whatsoever. That is
      the case this function exists for.

    A log file is written in every case, so there is something to ask for over email.
    """
    print(title, file=sys.stderr)
    print(detail, file=sys.stderr)
    try:
        LOG.write_text(f"{title}\n\n{detail}\n")
        where = f"\n\nThe details are in {LOG}"
    except OSError:
        where = ""

    if sys.platform == "darwin" and not sys.stderr.isatty():
        message = _applescript_string(f"{title}{where}")
        try:
            subprocess.run(
                ["osascript", "-e",
                 f"display dialog {message} with title \"CapaNet Play\" buttons "
                 f"{{\"OK\"}} default button 1 with icon stop"],
                check=False, timeout=120,
            )
        except (OSError, subprocess.SubprocessError):
            pass        # a dialog that will not open must not replace the real error
    elif sys.stdin is not None and sys.stdin.isatty():
        # Not only Windows: a double-clicked binary on a Linux desktop closes its
        # terminal just as fast. Harmless when there was a shell to return to.
        try:
            input("\nPress Enter to close...")
        except (EOFError, KeyboardInterrupt):
            pass


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="capanet-play", description="Play against CapaNet in your browser."
    )
    ap.add_argument(
        "--port",
        type=int,
        default=0,
        help="port to listen on; 0 picks a free one, which is what you want",
    )
    ap.add_argument("--no-browser", action="store_true", help="print the URL instead")
    ap.add_argument("--seed", type=int, default=None, help="fix the move sampling RNG")
    ap.add_argument(
        "--skip-verify",
        action="store_true",
        help="skip the golden-vector check (for debugging the check itself)",
    )
    args = ap.parse_args(argv)

    try:
        httpd, url = serve(port=args.port, seed=args.seed, skip_verify=args.skip_verify)
    except GoldenMismatch as exc:
        # Reported rather than raised: a traceback would bury the one thing the reader
        # needs, which is that the model and the app disagree and the app is at fault.
        report_fatal("CapaNet failed its own self-check and will not start.", str(exc))
        return 2
    except Exception:
        # Anything else -- a port in use, a missing bundle file, an unreadable model --
        # would otherwise be a traceback into a console nobody sees.
        report_fatal("CapaNet could not start.", traceback.format_exc())
        return 2

    # flush=True, and it is not cosmetic. Python block-buffers stdout whenever it is not
    # a terminal, so a redirected run -- `capanet-play > log`, a CI step, a wrapper
    # script -- holds these lines in the buffer, and the process then serves forever and
    # never flushes it. The user sees an empty log and concludes the app did not start,
    # which is exactly what it looked like in CI.
    print(f"CapaNet is running at {url}", flush=True)
    print("Close this window to stop.", flush=True)
    if not args.no_browser:
        # After the server is listening, so the first request cannot lose the race.
        threading.Thread(target=webbrowser.open, args=(url,), daemon=True).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
