"""The script PyInstaller freezes. It exists only to give the package a parent.

Pointing PyInstaller at `capanet_play/__main__.py` looks right and is not: the frozen
bootloader runs that file as a top-level script, so it has no package context, and its
first relative import dies with

    ImportError: attempted relative import with no known parent package

before a single line of the app runs. The same file is perfectly importable as
`python -m capanet_play`; the difference is only how the bootloader enters it. So the
entry point is a real import of the installed package, and `__main__.py` keeps its
relative imports.

`tests/test_app.py` runs this file the same way the bootloader does, which is what turns
"the build is broken" into a test failure a minute after the mistake instead of a failed
release.
"""

from capanet_play.__main__ import main

raise SystemExit(main())
