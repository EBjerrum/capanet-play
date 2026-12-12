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
ICONS = ROOT / "packaging" / "icons"

# The icon is the only thing a cautious user sees before deciding whether to trust the
# download, so it is worth the two files. Linux has no equivalent slot in the binary --
# desktop environments read .desktop entries instead -- and PyInstaller ignores the
# argument there, so None is correct rather than a gap.
if sys.platform == "win32":
    ICON = str(ICONS / "capanet.ico")
elif sys.platform == "darwin":
    ICON = str(ICONS / "capanet.icns")
else:
    ICON = None

datas = [
    # The model bundle: weights plus meta.json, which carries the feature configuration
    # and the golden vectors the app checks itself against at startup.
    (str(ROOT / "capanet_play" / "model"), "capanet_play/model"),
    # The single-page UI.
    (str(ROOT / "capanet_play" / "web"), "capanet_play/web"),
]

a = Analysis(  # noqa: F821
    # packaging/entry.py, NOT capanet_play/__main__.py. The bootloader runs the entry
    # script as a top-level module, so a file with relative imports fails immediately;
    # entry.py imports the package properly instead. See its docstring.
    [str(ROOT / "packaging" / "entry.py")],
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
    icon=ICON,
)

if sys.platform == "darwin":
    # An .app as well as the bare binary, and both ship.
    #
    # The earlier note here said an unsigned .app was pointless because Gatekeeper
    # refuses it. That is half right: Gatekeeper refuses an unsigned *anything*
    # downloaded from the internet, bare binary included, and the escape hatch --
    # right-click, Open, confirm once -- is the same for both. What the .app adds is that
    # a Mac user recognises it: it has the knight icon in Finder, it opens with a
    # double-click, and it does not drop them into Terminal. The bare binary stays in the
    # archive for anyone who wants to run it from a shell or pass it flags.
    #
    # `console=True` above is kept. Inside an .app there is no terminal to write to, so
    # stdout goes nowhere and the app relies on opening the browser by itself -- which it
    # does. A startup failure is the case that would otherwise be silent, and
    # `_report_fatal` in __main__.py puts that on screen with osascript instead.
    app = BUNDLE(  # noqa: F821
        exe,
        name="CapaNet Play.app",
        icon=str(ICONS / "capanet.icns"),
        bundle_identifier="dk.capanet.play",
        info_plist={
            "CFBundleName": "CapaNet Play",
            "CFBundleDisplayName": "CapaNet Play",
            "CFBundleShortVersionString": "0.1.0",
            # The app is a local web server with a UI in the browser; it has no Cocoa
            # windows of its own, so it must not claim to be a document-based app.
            "NSHighResolutionCapable": True,
            "LSApplicationCategoryType": "public.app-category.board-games",
        },
    )
