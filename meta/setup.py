# SPDX-License-Identifier: MIT
"""Ship ``tinyfused-auto.pth`` at the site-packages root next to the ``tinyfused`` package.

A ``.pth`` file only runs from a site directory itself, so ``build_py`` copies
it to the root of the build tree instead of into a package, and in an editable
build to the root of the editable wheel. The file does nothing unless
``TINYFUSED_AUTO=1``.
"""

from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py as _build_py

PTH = "tinyfused-auto.pth"
SOURCE = Path(__file__).resolve().parent / "src" / PTH


class build_py(_build_py):
    """Build the packages, then place the hook at the build-tree root."""

    def run(self) -> None:
        """Copy the packages and the ``.pth`` hook."""
        super().run()
        self.copy_file(str(SOURCE), str(Path(self.build_lib) / PTH))
        if self.editable_mode:
            # An editable wheel ships the unpacked-wheel root, not build_lib.
            root = self.get_finalized_command("install").install_lib
            self.copy_file(str(SOURCE), str(Path(root) / PTH))

    def get_outputs(self, include_bytecode: bool = True) -> list[str]:
        """List the built files, including the ``.pth`` hook."""
        return [*super().get_outputs(include_bytecode), str(Path(self.build_lib) / PTH)]


setup(cmdclass={"build_py": build_py})
