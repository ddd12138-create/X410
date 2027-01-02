"""QLabel that fits a pixmap without letting the pixmap grow the layout."""

from __future__ import annotations

from PyQt5.QtCore import QSize, Qt
from PyQt5.QtGui import QPixmap
from PyQt5.QtWidgets import QLabel, QSizePolicy


class FitImageLabel(QLabel):
    def __init__(self, text: str = "", parent=None, hint: QSize | None = None):
        super().__init__(text, parent)
        self._source = QPixmap()
        self._hint = hint or QSize(320, 180)
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(120, 90)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.setScaledContents(False)

    def sizeHint(self) -> QSize:
        return QSize(self._hint)

    def minimumSizeHint(self) -> QSize:
        return QSize(120, 90)

    def set_image(self, pix: QPixmap) -> None:
        self._source = QPixmap(pix)
        self._refresh()

    def clear_image(self, text: str = "") -> None:
        self._source = QPixmap()
        self.setPixmap(QPixmap())
        if text:
            self.setText(text)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._refresh()

    def _refresh(self) -> None:
        if self._source.isNull():
            return
        area = self.contentsRect().size()
        if area.width() < 8 or area.height() < 8:
            return
        scaled = self._source.scaled(area, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        super().setPixmap(scaled)
