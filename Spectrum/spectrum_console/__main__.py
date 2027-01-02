"""python -m spectrum_console"""

from __future__ import annotations

import sys

from PyQt5.QtWidgets import QApplication

from .main_window import SpectrumMainWindow


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("X410 Console")
    app.setStyle("Fusion")
    win = SpectrumMainWindow()
    win.show()
    return app.exec_()


if __name__ == "__main__":
    raise SystemExit(main())
