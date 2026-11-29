# PyInstaller spec: one file, no installer, no Python on the target machine.
#
# Run from the repository root:
#     pyinstaller packaging/capanet-play.spec
#
# Written to behave identically on Linux and Windows, because Linux ships first and
# Windows is the likely next target. Everything platform-specific is either derived
# (`os.pathsep` for the data separator is avoided entirely by using tuples) or guarded
# below with an explicit comment about why.
#
# The bundle is small because the app has two dependencies. There is no PyTorch here:
# capanet_play/net.py runs the network in numpy, and capanet_play/verify.py checks that
# it gets the same answers, which is what makes leaving the framework out honest rather
# than merely convenient.

import sys
from pathlib import Path

# SPECPATH is injected by PyInstaller; the repository root is its parent.
ROOT = Path(SPECPATH).parent  # noqa: F821

datas = [
    # The model bundle: weights plus meta.json, which carries the feature configuration
    # and the golden vectors the app checks itself against at startup.
    (str(ROOT / "capanet_play" / "model"), "capanet_play/model"),
    # The single-page UI.
    (str(ROOT / "capanet_play" / "web"), "capanet_play/web"),
]

a = Analysis(  # noqa: F821
    [str(ROOT / "capanet_play" / "__main__.py")],
    pathex=[str(ROOT)],
    binaries=[],
    datas=datas,
    # chess.svg is imported by name in server.py, so PyInstaller finds it -- but it is
    # listed anyway because the piece glyphs come from it and an empty board would be a
    # confusing way to discover a missing module.
    hiddenimports=["chess", "chess.svg", "numpy"],
    hookspath=[],
    runtime_hooks=[],
    # Nothing here should ever pull these in. Listing them means a stray import turns
    # into a build-time failure instead of a 1.5 GiB executable nobody will download.
    excludes=[
        "torch",
        "lightning",
        "pytorch_lightning",
        "onnx",
        "onnxruntime",
        "matplotlib",
        "pandas",
        "scipy",
        "PIL",
        "tkinter",
        "IPython",
        "pytest",
    ],
    noarchive=False,
)
pyz = PYZ(a.pure)  # noqa: F821

exe = EXE(  # noqa: F821
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    name="capanet-play",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    # A console on every platform, deliberately. The app prints the URL it is serving
    # and the result of its self-check, and on Windows a windowed build has no stdout at
    # all -- `print` there can raise, so a GUI-mode build would also have to stop
    # printing. Seeing the URL is worth more than hiding a terminal window.
    console=True,
    disable_windowed_traceback=False,
    # Only consulted on macOS; harmless elsewhere. Universal2 would need universal
    # wheels for numpy, so the arch is left native and the CI matrix decides.
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=None,
)

if sys.platform == "darwin":
    # Unsigned .app bundles are refused by Gatekeeper with no obvious way round it, so
    # the plain executable is the more useful artifact until there is a Developer ID to
    # sign with. Left here as a marker of the decision rather than as dead config.
    pass
