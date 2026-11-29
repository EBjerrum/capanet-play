"""Entry point: start the server, open a browser, stay out of the way.

Deliberately not a bash script. The current chessnet engine wrapper is one, which is
fine on this machine and useless on Windows -- and Windows is where this app is most
likely to end up next. Everything here is stdlib Python with no shell, no hardcoded
separators, and no assumption about where it is installed.
"""

from __future__ import annotations

import argparse
import sys
import threading
import webbrowser

from .server import GoldenMismatch, serve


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
        # Printed rather than raised: a traceback would bury the one thing the reader
        # needs, which is that the model and the app disagree and the app is at fault.
        print("CapaNet failed its own self-check and will not start.\n", file=sys.stderr)
        print(exc, file=sys.stderr)
        return 2

    print(f"CapaNet is running at {url}")
    print("Close this window to stop.")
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
