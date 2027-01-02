"""QProcess wrapper: launch Spectrum waterfall_live_bridge.py (no bash)."""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from typing import Optional

from PyQt5.QtCore import QObject, QProcess, QProcessEnvironment, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap

from .paths import (
    BRIDGE_PY,
    CLA_WEIGHT,
    CFG_YAML,
    DET_WEIGHT,
    RFUAV_ROOT,
    ensure_env,
)


@dataclass
class WaterfallParams:
    iq_path: str = ""
    mode: str = "single"  # single | two_stage (live both = energy+ResNet)
    source: str = "file"  # file | live
    detect: bool = True
    loop: bool = True
    fps: float = 11.0
    conf_threshold: float = 30.0
    frame_gap: int = 48
    time_scale: int = 384
    infer_every: int = 8
    detect_every: int = 1
    bbox_percentile: int = 65
    snr_min_db: float = 3.5
    jpeg_quality: int = 45
    width: int = 960
    height: int = 480
    workers: int = 4
    device: str = "cpu"
    max_frames: int = 0
    recog_mode: str = "three_track"  # drone_capture | aligned_two_stage | three_track
    box_source: str = "energy"  # energy | yolo | hybrid
    dev_args: str = (
        "type=x4xx,mgmt_addr=192.168.50.2,"
        "addr=192.168.10.2,second_addr=192.168.11.2,"
        "third_addr=192.168.12.2,fourth_addr=192.168.13.2"
    )
    center_freq_hz: float = 2.44e9
    rx_gain_db: float = 30.0
    sample_rate_hz: float = 24.576e6
    clock_ref: str = ""


def _apply_waterfall_column(img: QImage, scroll_px: int, col_w: int, bgr: bytes) -> Optional[QImage]:
    if img.isNull() or scroll_px <= 0 or col_w <= 0:
        return None
    inner_w, inner_h = img.width(), img.height()
    if col_w > inner_w or scroll_px > inner_w:
        return None
    if len(bgr) != col_w * inner_h * 3:
        return None
    try:
        import numpy as np
    except ImportError:
        return None
    out = img.convertToFormat(QImage.Format_BGR888)
    bpl = out.bytesPerLine()
    buf = out.bits()
    buf.setsize(bpl * inner_h)
    arr = np.frombuffer(buf, dtype=np.uint8).reshape(inner_h, bpl)[:, : inner_w * 3].reshape(
        inner_h, inner_w, 3
    ).copy()
    strip = np.frombuffer(bgr, dtype=np.uint8).reshape(inner_h, col_w, 3)
    arr[:, :-scroll_px, :] = arr[:, scroll_px:, :]
    arr[:, -col_w:, :] = strip
    return QImage(arr.data, inner_w, inner_h, inner_w * 3, QImage.Format_BGR888).copy()


class BridgeWorker(QObject):
    logMessage = pyqtSignal(str)
    frameReady = pyqtSignal(QPixmap)
    detectInfo = pyqtSignal(dict)
    detectSpectrogram = pyqtSignal(dict)
    captureReady = pyqtSignal(dict)
    snapshotSaved = pyqtSignal(str)
    finished = pyqtSignal(bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._proc = QProcess(self)
        self._running = False
        self._stdout_buf = bytearray()
        self._bin_mode: Optional[str] = None  # None | "length" | "payload"
        self._bin_expected = 0
        self._bin_kind: Optional[str] = None  # "frame" | "col"
        self._pending_col_meta: Optional[dict] = None
        self._waterfall_buffer = QImage()
        self._proc.readyReadStandardOutput.connect(self._on_stdout)
        self._proc.readyReadStandardError.connect(self._on_stderr)
        self._proc.finished.connect(self._on_finished)
        self._proc.errorOccurred.connect(self._on_error)

    @property
    def is_running(self) -> bool:
        return self._running

    def start(self, params: WaterfallParams) -> None:
        if self._running:
            return
        if not BRIDGE_PY.is_file():
            self.logMessage.emit(f"Bridge not found: {BRIDGE_PY}\n")
            self.finished.emit(False)
            return
        if not RFUAV_ROOT.is_dir():
            self.logMessage.emit(f"RFUAV_ROOT missing: {RFUAV_ROOT}\n")
            self.finished.emit(False)
            return

        source = (params.source or "file").strip().lower()
        args = [
            "-u",
            str(BRIDGE_PY),
            "--source", source,
            "--mode", params.mode,
            "--display-mode", "rolling",
            "--scroll-profile", "smooth",
            "--frame-gap", str(params.frame_gap),
            "--fps", str(params.fps),
            "--time-scale", str(params.time_scale),
            "--width", str(params.width),
            "--height", str(params.height),
            "--workers", str(params.workers),
            "--conf-threshold", str(params.conf_threshold),
            "--jpeg-quality", str(params.jpeg_quality),
            "--infer-every", str(params.infer_every),
            "--detect-every", str(params.detect_every),
            "--bbox-percentile", str(params.bbox_percentile),
            "--snr-min-db", str(params.snr_min_db),
            "--energy-min-db", "2.5",
            "--device", params.device,
            "--cla-weight", str(CLA_WEIGHT),
            "--cfg", str(CFG_YAML),
            "--det-weight", str(DET_WEIGHT),
            "--recog-mode", params.recog_mode,
            "--recog-duration", "0.1",
            "--recog-nfft", "1024",
            "--detect-every-sec", "0.50",
            "--capture-jpeg-quality", "85",
            "--frame-inner-only",
        ]
        if params.recog_mode == "drone_capture":
            args.extend([
                "--recog-out-w", "960",
                "--recog-out-h", "720",
                "--domain-max-rows", "2048",
            ])
        elif params.recog_mode == "aligned_two_stage":
            args.extend([
                "--recog-out-w", "640",
                "--recog-out-h", "480",
            ])
        if params.recog_mode not in ("aligned_two_stage", "drone_capture"):
            args.extend([
                "--box-max-miss", "5",
                "--tail-fraction", "0.55",
                "--roi-right-frac", "0.75",
                "--box-max-width-frac", "0.85",
                "--box-source", params.box_source or "energy",
                "--box-every", "2",
                "--yolo-box-every", "10",
                "--yolo-box-interval-sec", "1.0",
                "--domain-max-rows", "768",
                "--identity-label-ttl", "3",
                "--coast-snr", "6.5",
                "--identity-max-crops", "3",
                "--identity-max-rows", "8192",
                "--project-boxes",
            ])
            if (params.box_source or "energy") == "energy":
                args.extend(["--smooth-display", "--no-yolo-refine"])
            if params.recog_mode == "three_track":
                args.extend(["--detect-every-sec", "0.50"])
        if source == "live":
            args.extend([
                "--dev-args", params.dev_args.strip(),
                "--fc", str(params.center_freq_hz),
                "--gain", str(params.rx_gain_db),
                "--fs", str(params.sample_rate_hz),
                "--require-uhd",
            ])
            if params.clock_ref.strip():
                args.extend(["--ref", params.clock_ref.strip()])
        elif params.iq_path.strip():
            args.extend(["--iq", params.iq_path.strip()])
        if params.detect:
            args.append("--detect")
        if params.loop and source != "live":
            args.append("--loop")
        if params.max_frames > 0:
            args.extend(["--max-frames", str(params.max_frames)])

        self._stdout_buf.clear()
        self._bin_mode = None
        self._bin_expected = 0
        self._bin_kind = None
        self._pending_col_meta = None
        self._waterfall_buffer = QImage()
        self._running = True
        env = ensure_env()
        qenv = QProcessEnvironment.systemEnvironment()
        for k, v in env.items():
            qenv.insert(k, str(v))
        self._proc.setProcessEnvironment(qenv)
        self._proc.setProgram(sys.executable)
        self._proc.setArguments(args)
        self._proc.setProcessChannelMode(QProcess.SeparateChannels)
        self.logMessage.emit(f"Launching: {sys.executable} {' '.join(args)}\n")
        self._proc.start()

    def stop(self) -> None:
        if not self._running:
            return
        self._send("stop\n")
        if self._proc.state() != QProcess.NotRunning:
            self._proc.terminate()
            if not self._proc.waitForFinished(4000):
                self._proc.kill()

    def set_paused(self, paused: bool) -> None:
        self._send("pause\n" if paused else "resume\n")

    def request_snapshot(self) -> None:
        self._send("snapshot\n")

    def _send(self, cmd: str) -> None:
        if self._proc.state() == QProcess.Running:
            self._proc.write(cmd.encode("utf-8"))

    def _emit_frame_pixmap(self, pix: QPixmap) -> None:
        if not pix.isNull():
            self.frameReady.emit(pix)

    def _on_stdout(self) -> None:
        self._stdout_buf.extend(self._proc.readAllStandardOutput().data())
        self._process_stdout_buffer()

    def _process_stdout_buffer(self) -> None:
        import struct

        max_bin = 16 * 1024 * 1024
        while True:
            if self._bin_mode == "length":
                if len(self._stdout_buf) < 4:
                    return
                (length,) = struct.unpack("<I", self._stdout_buf[:4])
                del self._stdout_buf[:4]
                if length <= 0 or length > max_bin:
                    self.logMessage.emit(f"Waterfall: invalid binary length {length}\n")
                    self._bin_mode = None
                    self._bin_expected = 0
                    self._bin_kind = None
                    continue
                self._bin_expected = length
                self._bin_mode = "payload"
            if self._bin_mode == "payload":
                if len(self._stdout_buf) < self._bin_expected:
                    return
                payload = bytes(self._stdout_buf[: self._bin_expected])
                del self._stdout_buf[: self._bin_expected]
                kind = self._bin_kind
                self._bin_mode = None
                self._bin_expected = 0
                self._bin_kind = None
                if kind == "col":
                    self._deliver_col_raw(payload)
                elif kind == "frame":
                    pix = QPixmap()
                    if pix.loadFromData(payload, "JPG"):
                        self._waterfall_buffer = pix.toImage().convertToFormat(QImage.Format_BGR888).copy()
                        self._emit_frame_pixmap(QPixmap.fromImage(self._waterfall_buffer))
                continue

            idx = self._stdout_buf.find(b"\n")
            if idx < 0:
                return
            line = bytes(self._stdout_buf[:idx]).strip()
            del self._stdout_buf[: idx + 1]
            if line:
                self._handle_line(line)

    def _deliver_col_raw(self, payload: bytes) -> None:
        meta = self._pending_col_meta or {}
        self._pending_col_meta = None
        if self._waterfall_buffer.isNull():
            self.logMessage.emit("Waterfall: COL_BIN before keyframe �?ignored\n")
            return
        scroll_px = int(meta.get("scroll_px") or 0)
        col_w = int(meta.get("col_w") or 0)
        inner_w = int(meta.get("inner_w") or self._waterfall_buffer.width())
        inner_h = int(meta.get("inner_h") or self._waterfall_buffer.height())
        fmt = str(meta.get("fmt") or "bgr")
        paste_w = col_w
        bgr = payload
        if fmt == "jpeg":
            pix = QPixmap()
            if not pix.loadFromData(payload, "JPG"):
                self.logMessage.emit("Waterfall: COL_BIN JPEG decode failed\n")
                return
            strip = pix.toImage().convertToFormat(QImage.Format_BGR888)
            paste_w = strip.width()
            try:
                import numpy as np

                bpl = strip.bytesPerLine()
                buf = strip.bits()
                buf.setsize(bpl * strip.height())
                bgr = bytes(np.frombuffer(buf, dtype=np.uint8)[: strip.height() * bpl][:, : paste_w * 3])
            except ImportError:
                self.logMessage.emit("Waterfall: COL_BIN JPEG needs numpy for paste\n")
                return
        if self._waterfall_buffer.width() != inner_w or self._waterfall_buffer.height() != inner_h:
            self.logMessage.emit("Waterfall: COL_BIN size mismatch �?ignored\n")
            return
        img = self._waterfall_buffer
        updated = _apply_waterfall_column(img, scroll_px, paste_w, bgr)
        if updated is not None:
            self._waterfall_buffer = updated
            self._emit_frame_pixmap(QPixmap.fromImage(self._waterfall_buffer))
        else:
            self.logMessage.emit(
                f"Waterfall: COL_BIN apply failed scroll={scroll_px} col={col_w}\n"
            )

    def _on_stderr(self) -> None:
        err = bytes(self._proc.readAllStandardError()).decode("utf-8", errors="replace")
        if err:
            self.logMessage.emit(err)

    def _on_finished(self, code: int, _status) -> None:
        self._running = False
        self.logMessage.emit(f"Bridge exited code={code}\n")
        self.finished.emit(code == 0)

    def _on_error(self, err) -> None:
        self.logMessage.emit(f"Process error: {err}\n")

    def _handle_line(self, line: bytes) -> None:
        try:
            text = line.decode("utf-8", errors="replace")
        except Exception:
            return
        colon = text.find(":")
        if colon <= 0:
            return
        tag, payload = text[:colon], text[colon + 1 :]
        if tag == "LOG":
            self.logMessage.emit(payload + "\n")
        elif tag == "STATUS":
            self.logMessage.emit(f"[waterfall] {payload}\n")
        elif tag == "ERROR":
            self.logMessage.emit(f"Waterfall error: {payload}\n")
        elif tag == "FRAME_META":
            try:
                json.loads(payload)
            except json.JSONDecodeError:
                pass
        elif tag == "FRAME":
            import base64

            jpeg = base64.b64decode(payload)
            pix = QPixmap()
            if pix.loadFromData(jpeg, "JPG"):
                self._waterfall_buffer = pix.toImage().convertToFormat(QImage.Format_BGR888)
                self._emit_frame_pixmap(pix)
        elif tag == "FRAME_BIN":
            self._bin_kind = "frame"
            self._bin_mode = "length"
        elif tag == "COL_META":
            try:
                self._pending_col_meta = json.loads(payload)
            except json.JSONDecodeError:
                self._pending_col_meta = None
        elif tag == "COL_BIN":
            self._bin_kind = "col"
            self._bin_mode = "length"
        elif tag == "DETECT":
            try:
                self.detectInfo.emit(json.loads(payload))
            except json.JSONDecodeError:
                pass
        elif tag == "SIGIMG":
            try:
                self.detectSpectrogram.emit(json.loads(payload))
            except json.JSONDecodeError:
                pass
        elif tag == "CAPTURE":
            try:
                self.captureReady.emit(json.loads(payload))
            except json.JSONDecodeError:
                pass
        elif tag == "SNAP":
            self.snapshotSaved.emit(payload)
        elif tag == "EXIT":
            self.logMessage.emit(f"EXIT:{payload}\n")
