"""Spectrum-tab style offline UI (IQ file + detection). No Live SDR."""

from __future__ import annotations

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QPixmap
from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from .bridge_worker import BridgeWorker, WaterfallParams
from .drone_capture_panel import DroneCapturePanel
from .paths import CLA_WEIGHT, CFG_YAML, DET_WEIGHT, default_iq


STYLE = """
QMainWindow, QWidget { background: #1a1d24; color: #e6e6e6; }
QGroupBox { border: 1px solid #3a3f4b; margin-top: 8px; padding-top: 10px; font-weight: 600; }
QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 4px; color: #9ad1ff; }
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QTextEdit {
  background: #12151a; border: 1px solid #3a3f4b; padding: 3px; color: #eee;
}
QPushButton {
  background: #2b3340; border: 1px solid #4a5568; padding: 6px 12px; border-radius: 3px;
}
QPushButton:hover { background: #364153; }
QPushButton:disabled { color: #777; }
QCheckBox, QLabel { color: #ddd; }
"""


class SpectrumMainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Spectrum Console — RFUAV IQ Detection (Windows offline)")
        self.resize(1280, 820)
        self.setStyleSheet(STYLE)

        self._bridge = BridgeWorker(self)
        self._paused = False
        self._use_drone_capture = True

        self._bridge.logMessage.connect(self._on_log)
        self._bridge.frameReady.connect(self._on_frame)
        self._bridge.detectInfo.connect(self._on_detect)
        self._bridge.captureReady.connect(self._on_capture)
        self._bridge.detectSpectrogram.connect(self._on_sigimg_legacy)
        self._bridge.snapshotSaved.connect(lambda p: self._on_log(f"Snapshot saved: {p}\n"))
        self._bridge.finished.connect(self._on_finished)

        root = QWidget()
        self.setCentralWidget(root)
        root_l = QVBoxLayout(root)
        root_l.setContentsMargins(6, 6, 6, 6)

        split = QSplitter(Qt.Horizontal)
        root_l.addWidget(split, 1)

        left = QWidget()
        left_l = QVBoxLayout(left)
        left_l.setContentsMargins(0, 0, 0, 0)
        self._wf_status = QLabel("Waterfall: idle")
        self._wf_status.setStyleSheet("color:#888;font-size:11px;")
        self._display = QLabel("Waterfall display")
        self._display.setAlignment(Qt.AlignCenter)
        self._display.setMinimumSize(640, 400)
        self._display.setStyleSheet("background:#0a0c10;border:1px solid #333;")
        self._display.setScaledContents(False)
        left_l.addWidget(self._wf_status)
        left_l.addWidget(self._display, 1)
        split.addWidget(left)

        right = QWidget()
        right_l = QVBoxLayout(right)
        right_l.setContentsMargins(0, 0, 0, 0)
        self._detect_status = QLabel("Detection: idle")
        self._detect_status.setStyleSheet("color:#9ad1ff;font-weight:600;")
        self._capture_panel = DroneCapturePanel()
        right_l.addWidget(self._detect_status)
        right_l.addWidget(self._capture_panel, 1)
        meta = QLabel(
            f"Weights: {CLA_WEIGHT.name}  |  CFG: {CFG_YAML.name}  |  DET: {DET_WEIGHT.name}"
        )
        meta.setStyleSheet("color:#888;font-size:11px;")
        right_l.addWidget(meta)
        split.addWidget(right)
        split.setStretchFactor(0, 1)
        split.setStretchFactor(1, 1)

        ctrl = QGroupBox("Controls")
        form = QFormLayout(ctrl)

        iq_row = QHBoxLayout()
        self._iq_edit = QLineEdit()
        iq0 = default_iq()
        self._iq_edit.setText(str(iq0) if iq0 else "")
        self._iq_edit.setPlaceholderText("Select pack*_0-1s.iq under IQ_dataset/RFUAV")
        browse = QPushButton("Browse…")
        browse.clicked.connect(self._browse_iq)
        iq_row.addWidget(self._iq_edit, 1)
        iq_row.addWidget(browse)
        form.addRow("IQ path:", iq_row)

        row2 = QHBoxLayout()
        self._fps = QDoubleSpinBox()
        self._fps.setRange(1.0, 30.0)
        self._fps.setValue(11.0)
        row2.addWidget(QLabel("FPS:"))
        row2.addWidget(self._fps)
        self._conf = QDoubleSpinBox()
        self._conf.setRange(0.0, 100.0)
        self._conf.setValue(30.0)
        row2.addWidget(QLabel("Conf %:"))
        row2.addWidget(self._conf)
        self._gap = QSpinBox()
        self._gap.setRange(16, 4096)
        self._gap.setValue(48)
        row2.addWidget(QLabel("Scroll:"))
        row2.addWidget(self._gap)
        self._hist = QSpinBox()
        self._hist.setRange(128, 2048)
        self._hist.setValue(384)
        row2.addWidget(QLabel("History:"))
        row2.addWidget(self._hist)
        form.addRow(row2)

        row3 = QHBoxLayout()
        self._pipeline = QComboBox()
        self._pipeline.addItems(
            ["Drone capture (demo)", "Legacy three-track", "Aligned sidebar (plan B)"]
        )
        row3.addWidget(QLabel("Pipeline:"))
        row3.addWidget(self._pipeline)
        self._mode = QComboBox()
        self._mode.addItems(["single", "two_stage"])
        row3.addWidget(self._mode)
        self._detect = QCheckBox("Enable detection")
        self._detect.setChecked(True)
        row3.addWidget(self._detect)
        self._loop = QCheckBox("Loop IQ")
        self._loop.setChecked(True)
        row3.addWidget(self._loop)
        form.addRow(row3)

        btn_row = QHBoxLayout()
        self._start = QPushButton("Start waterfall")
        self._pause = QPushButton("Pause")
        self._stop = QPushButton("Stop")
        self._snap = QPushButton("Save snapshot")
        self._start.clicked.connect(self._on_start)
        self._pause.clicked.connect(self._on_pause)
        self._stop.clicked.connect(self._on_stop)
        self._snap.clicked.connect(self._on_snap)
        for b in (self._start, self._pause, self._stop, self._snap):
            btn_row.addWidget(b)
        form.addRow(btn_row)
        self._set_running_ui(False)

        self._log = QTextEdit()
        self._log.setReadOnly(True)
        self._log.setMaximumHeight(140)
        root_l.addWidget(ctrl)
        root_l.addWidget(self._log)

        self._on_log(
            "Offline Spectrum console ready.\n"
            "Left: rolling waterfall (no detection overlays). "
            "Right: official spectrogram captures with YOLO+ResNet.\n"
        )

    def _browse_iq(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Select IQ file", self._iq_edit.text() or str(default_iq() or ""),
            "IQ files (*.iq);;All (*.*)",
        )
        if path:
            self._iq_edit.setText(path)

    def _pipeline_recog_mode(self) -> str:
        idx = self._pipeline.currentIndex()
        if idx == 0:
            return "drone_capture"
        if idx == 1:
            return "three_track"
        return "aligned_two_stage"

    def _on_start(self) -> None:
        iq = self._iq_edit.text().strip()
        if not iq:
            QMessageBox.warning(self, "IQ required", "Please select an IQ file.")
            return
        if not CLA_WEIGHT.is_file():
            QMessageBox.critical(
                self, "Weights missing",
                f"Missing classifier weights:\n{CLA_WEIGHT}\nRun: python tools/download_rfuav_weights.py",
            )
            return
        recog_mode = self._pipeline_recog_mode()
        self._use_drone_capture = recog_mode == "drone_capture"
        self._capture_panel.clear_gallery()
        params = WaterfallParams(
            iq_path=iq,
            mode=self._mode.currentText(),
            detect=self._detect.isChecked(),
            loop=self._loop.isChecked(),
            fps=float(self._fps.value()),
            conf_threshold=float(self._conf.value()),
            frame_gap=int(self._gap.value()),
            time_scale=int(self._hist.value()),
            infer_every=8,
            bbox_percentile=65,
            device="cpu",
            recog_mode=recog_mode,
        )
        self._paused = False
        self._pause.setText("Pause")
        self._set_running_ui(True)
        self._bridge.start(params)

    def _on_pause(self) -> None:
        if not self._bridge.is_running:
            return
        self._paused = not self._paused
        self._bridge.set_paused(self._paused)
        self._pause.setText("Resume" if self._paused else "Pause")

    def _on_stop(self) -> None:
        self._bridge.stop()
        self._set_running_ui(False)

    def _on_snap(self) -> None:
        self._bridge.request_snapshot()

    def _set_running_ui(self, running: bool) -> None:
        self._start.setEnabled(not running)
        self._pause.setEnabled(running)
        self._stop.setEnabled(running)
        self._snap.setEnabled(running)

    def _on_finished(self, _ok: bool) -> None:
        self._set_running_ui(False)
        self._paused = False
        self._pause.setText("Pause")

    def _on_log(self, msg: str) -> None:
        self._log.moveCursor(self._log.textCursor().End)
        self._log.insertPlainText(msg)
        self._log.moveCursor(self._log.textCursor().End)

    def _on_frame(self, pix: QPixmap) -> None:
        scaled = pix.scaled(
            self._display.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        self._display.setPixmap(scaled)
        self._wf_status.setText("Waterfall: live")

    def _on_detect(self, info: dict) -> None:
        dets = info.get("detections") or []
        energy = info.get("energy_db", 0)
        src = info.get("source") or ""
        snap = info.get("snap_id")
        primary = info.get("primary_label") or ""
        primary_p = info.get("primary_conf") or 0
        infer_ms = info.get("infer_ms")
        prefix = ""
        if src == "drone_capture":
            prefix = "capture "
        elif src == "aligned_two_stage":
            prefix = "aligned "
        elif src == "rfuav_snapshot":
            prefix = f"snap#{snap} " if snap is not None else "snapshot "
        if not dets:
            extra = ""
            if src in ("aligned_two_stage", "drone_capture") and primary and primary != "noise":
                extra = f" — {primary} {primary_p:.0f}%"
            elif src in ("aligned_two_stage", "drone_capture"):
                extra = " — scanning"
            ms = f" {infer_ms:.0f}ms" if infer_ms is not None else ""
            self._detect_status.setText(
                f"Detection: {prefix}scanning  E={energy} dB{extra}{ms}"
            )
            return
        parts = [f"{d.get('label','?')} {d.get('prob',0):.0f}%" for d in dets]
        self._detect_status.setText(
            f"{prefix}{len(dets)} target(s) — " + " | ".join(parts)
        )

    def _on_capture(self, payload: dict) -> None:
        if not self._use_drone_capture:
            return
        self._capture_panel.apply_capture(payload)

    def _on_sigimg_legacy(self, payload: dict) -> None:
        if self._use_drone_capture:
            return
        if not payload.get("jpeg"):
            return
        legacy = dict(payload)
        legacy["publish"] = True
        self._capture_panel.apply_capture(legacy)

    def closeEvent(self, event) -> None:
        if self._bridge.is_running:
            self._bridge.stop()
        super().closeEvent(event)
