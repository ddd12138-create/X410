"""Right-side hero + thumbnail strip for drone_capture CAPTURE payloads."""

from __future__ import annotations

import base64
from typing import Optional

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtGui import QPixmap
from PyQt5.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)


class _ThumbButton(QLabel):
    clicked = pyqtSignal(int)

    def __init__(self, index: int, parent=None):
        super().__init__(parent)
        self._index = index
        self.setFixedSize(168, 96)
        self.setAlignment(Qt.AlignCenter)
        self.setStyleSheet(
            "background:#0e1116;border:1px solid #333;border-radius:2px;"
        )
        self.setCursor(Qt.PointingHandCursor)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.LeftButton:
            self.clicked.emit(self._index)
        super().mousePressEvent(event)

    def set_index(self, index: int) -> None:
        self._index = index


class DroneCapturePanel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._items: list[dict] = []
        self._hero_index = -1
        self._max_thumbs = 20

        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)

        self._hero = QLabel("Start waterfall — capture demo updates ~every 0.5s")
        self._hero.setMinimumHeight(400)
        self._hero.setAlignment(Qt.AlignCenter)
        self._hero.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._hero.setStyleSheet("background:#0a0c10;border:1px solid #333;")
        self._hero.setScaledContents(False)

        self._info = QLabel("Model: —")
        self._info.setStyleSheet("color:#9ad1ff;font-size:12px;padding:4px 0;")
        self._info.setWordWrap(True)

        self._strip = QWidget()
        self._strip_l = QHBoxLayout(self._strip)
        self._strip_l.setContentsMargins(0, 0, 0, 0)
        self._strip_l.setSpacing(6)
        self._strip_l.addStretch()

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setMaximumHeight(110)
        scroll.setWidget(self._strip)

        lay.addWidget(self._hero, 1)
        lay.addWidget(self._info)
        lay.addWidget(scroll)

    def clear_gallery(self) -> None:
        self._items.clear()
        self._hero_index = -1
        self._hero.setText("Waiting for detections…")
        self._hero.setPixmap(QPixmap())
        self._info.setText("Model: —")
        self._rebuild_strip()

    def apply_capture(self, payload: dict) -> None:
        jpeg_b64 = payload.get("jpeg") or ""
        if not jpeg_b64:
            self._update_info_scanning(payload)
            return

        raw = base64.b64decode(jpeg_b64)
        pix = QPixmap()
        if not pix.loadFromData(raw, "JPG"):
            return

        thumb_b64 = payload.get("thumb_jpeg") or ""
        thumb_pix = QPixmap()
        if thumb_b64:
            tr = base64.b64decode(thumb_b64)
            thumb_pix.loadFromData(tr, "JPG")
        if thumb_pix.isNull():
            thumb_pix = pix

        item = {
            "pix": pix,
            "thumb": thumb_pix,
            "label": payload.get("label", ""),
            "prob": payload.get("prob", 0),
            "iq_t0": payload.get("iq_t0"),
            "iq_t1": payload.get("iq_t1"),
            "infer_ms": payload.get("infer_ms"),
            "snap_id": payload.get("snap_id"),
            "n_boxes": payload.get("n_boxes"),
        }

        publish = bool(payload.get("publish"))
        hero_refresh = bool(payload.get("hero_refresh"))

        if publish:
            self._items.append(item)
            if len(self._items) > self._max_thumbs:
                self._items = self._items[-self._max_thumbs :]
            self._hero_index = len(self._items) - 1
            self._rebuild_strip()
        elif hero_refresh and self._hero_index >= 0:
            self._items[self._hero_index] = item
            self._rebuild_strip()

        self._show_hero(item)

    def _update_info_scanning(self, payload: dict) -> None:
        energy = payload.get("energy_db")
        infer_ms = payload.get("infer_ms")
        parts = ["scanning…"]
        if energy is not None:
            parts.append(f"E={energy} dB")
        if infer_ms is not None:
            parts.append(f"{infer_ms:.0f}ms")
        self._info.setText(" · ".join(parts))

    def _show_hero(self, item: dict) -> None:
        scaled = item["pix"].scaled(
            self._hero.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        self._hero.setPixmap(scaled)
        iq_t0 = item.get("iq_t0")
        iq_t1 = item.get("iq_t1")
        iq_s = ""
        if iq_t0 is not None and iq_t1 is not None:
            iq_s = f"  IQ [{float(iq_t0):.3f},{float(iq_t1):.3f}]s"
        ms = ""
        if item.get("infer_ms") is not None:
            ms = f"  {item['infer_ms']:.0f}ms"
        snap = item.get("snap_id")
        sid = f"  snap#{snap}" if snap is not None else ""
        nb = item.get("n_boxes")
        boxes = f"  boxes={nb}" if nb is not None else ""
        self._info.setText(
            f"{item.get('label', '?')} {float(item.get('prob', 0)):.0f}%"
            f"{iq_s}{ms}{sid}{boxes}"
        )

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._hero_index >= 0 and self._hero_index < len(self._items):
            self._show_hero(self._items[self._hero_index])

    def _rebuild_strip(self) -> None:
        while self._strip_l.count() > 0:
            w = self._strip_l.takeAt(0).widget()
            if w is not None:
                w.deleteLater()
        for i, it in enumerate(self._items):
            btn = _ThumbButton(i, self._strip)
            tp = it["thumb"].scaled(
                btn.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
            )
            btn.setPixmap(tp)
            if i == self._hero_index:
                btn.setStyleSheet(
                    "background:#0e1116;border:2px solid #9ad1ff;border-radius:2px;"
                )
            btn.clicked.connect(self._on_thumb)
            self._strip_l.addWidget(btn)
        self._strip_l.addStretch()

    def _on_thumb(self, index: int) -> None:
        if index < 0 or index >= len(self._items):
            return
        self._hero_index = index
        self._show_hero(self._items[index])
        self._rebuild_strip()
