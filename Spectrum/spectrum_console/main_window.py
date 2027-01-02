"""White Fusion X410 console matching the original Qt layout."""

from __future__ import annotations

import os
from datetime import datetime

from PyQt5.QtCore import QProcess, QProcessEnvironment, Qt
from PyQt5.QtGui import QPixmap
from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QStatusBar,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from .bridge_worker import BridgeWorker, WaterfallParams
from .drone_capture_panel import DroneCapturePanel
from .fit_image_label import FitImageLabel
from .paths import CLA_WEIGHT, CFG_YAML, DET_WEIGHT, default_iq

DEFAULT_DEV_ARGS = (
    "type=x4xx,mgmt_addr=192.168.50.2,"
    "addr=192.168.10.2,second_addr=192.168.11.2,"
    "third_addr=192.168.12.2,fourth_addr=192.168.13.2"
)
UHD_BIN = r"C:\Program Files\UHD\bin"

PANEL_STYLE = (
    "QLabel{background:#f4f4f4;color:#333;padding:12px;border:1px solid #c8c8c8;}"
)
WATERFALL_STYLE = (
    "QLabel{background:#0d1117;color:#7ee787;border:2px solid #30363d;padding:0px;}"
)
METRIC_TITLE = "QLabel{color:#666;font-size:11px;}"
METRIC_VALUE = "QLabel{color:#222;font-size:13px;font-weight:600;}"


def _uhd_env() -> QProcessEnvironment:
    env = QProcessEnvironment.systemEnvironment()
    path = env.value("PATH", "")
    if UHD_BIN.lower() not in path.lower():
        env.insert("PATH", UHD_BIN + os.pathsep + path)
    return env


class SpectrumMainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("USRP X410 Console")
        self.resize(1280, 860)

        self._bridge = BridgeWorker(self)
        self._paused = False
        self._use_drone_capture = False
        self._tool_proc = QProcess(self)
        self._tool_target: QLabel | QPlainTextEdit | None = None

        self._bridge.logMessage.connect(self._on_log)
        self._bridge.frameReady.connect(self._on_frame)
        self._bridge.detectInfo.connect(self._on_detect)
        self._bridge.captureReady.connect(self._on_capture)
        self._bridge.detectSpectrogram.connect(self._on_sigimg_legacy)
        self._bridge.snapshotSaved.connect(lambda p: self._on_log(f"Snapshot saved: {p}\n"))
        self._bridge.finished.connect(self._on_finished)
        self._tool_proc.readyReadStandardOutput.connect(self._on_tool_output)
        self._tool_proc.readyReadStandardError.connect(self._on_tool_output)
        self._tool_proc.finished.connect(self._on_tool_finished)

        self._setup_ui()
        self._on_source_changed()
        self._tabs.setCurrentIndex(3)
        self._append_log("White X410 console ready. Spectrum tab: energy + SNR boxes, ResNet identity.")
        self.statusBar().showMessage("Ready")

    def _setup_ui(self) -> None:
        central = QWidget(self)
        self.setCentralWidget(central)
        root = QVBoxLayout(central)

        bar = QGroupBox("Global connection", self)
        bar_l = QVBoxLayout(bar)
        args_row = QHBoxLayout()
        args_row.addWidget(QLabel("dev_args:"))
        self._dev_args = QLineEdit(DEFAULT_DEV_ARGS, self)
        args_row.addWidget(self._dev_args, 1)
        bar_l.addLayout(args_row)
        btn_row = QHBoxLayout()
        for text, slot in (
            ("Show IPs", self._on_show_ips),
            ("IP+Ping", self._on_ping),
            ("Connect", self._on_connect),
            ("Disconnect", self._on_disconnect),
            ("Clear log", self._on_clear_log),
        ):
            b = QPushButton(text, self)
            b.clicked.connect(slot)
            btn_row.addWidget(b)
        btn_row.addStretch()
        bar_l.addLayout(btn_row)
        root.addWidget(bar)

        split = QSplitter(Qt.Vertical, self)
        self._tabs = QTabWidget(self)
        self._tabs.addTab(self._make_connection_tab(), "Connection")
        self._tabs.addTab(self._make_verify_tab(), "Verify")
        self._tabs.addTab(self._make_rx_rate_tab(), "RX rate")
        self._tabs.addTab(self._make_spectrum_tab(), "Spectrum")
        self._tabs.addTab(self._make_txrx_tab(), "TX/RX")
        self._tabs.addTab(self._make_tools_tab(), "Tools")
        split.addWidget(self._tabs)

        log_box = QGroupBox("Log", self)
        log_l = QVBoxLayout(log_box)
        self._log = QPlainTextEdit(self)
        self._log.setReadOnly(True)
        log_l.addWidget(self._log)
        split.addWidget(log_box)
        split.setStretchFactor(0, 4)
        split.setStretchFactor(1, 2)
        root.addWidget(split, 1)
        self.setStatusBar(QStatusBar(self))

    def _panel_label(self, hint: str) -> QLabel:
        lab = QLabel(hint, self)
        lab.setWordWrap(True)
        lab.setMinimumHeight(220)
        lab.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        lab.setStyleSheet(PANEL_STYLE)
        return lab

    def _make_connection_tab(self) -> QWidget:
        w = QWidget(self)
        lay = QHBoxLayout(w)
        ctrl = QGroupBox("Connection control", self)
        cl = QVBoxLayout(ctrl)
        form = QFormLayout()
        self._mgmt_ip = QLineEdit("192.168.50.2", self)
        self._ch0_ip = QLineEdit("192.168.10.2", self)
        self._ch1_ip = QLineEdit("192.168.11.2", self)
        self._ch2_ip = QLineEdit("192.168.12.2", self)
        self._ch3_ip = QLineEdit("192.168.13.2", self)
        form.addRow("mgmt IP", self._mgmt_ip)
        form.addRow("data CH0 (.2)", self._ch0_ip)
        form.addRow("data CH1 (.2)", self._ch1_ip)
        form.addRow("data CH2 (.2)", self._ch2_ip)
        form.addRow("data CH3 (.2)", self._ch3_ip)
        hint = QLabel(
            "Host static IP: 192.168.10.1 / .11.1 / .12.1 / .13.1\n"
            "Management: 192.168.50.2",
            self,
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("color:#666;font-size:11px;")
        cl.addWidget(hint)
        cl.addLayout(form)
        apply_btn = QPushButton("Apply IPs → dev_args", self)
        apply_btn.clicked.connect(self._sync_dev_args_from_fields)
        cl.addWidget(apply_btn)
        refresh = QPushButton("Refresh IPs", self)
        refresh.clicked.connect(self._on_show_ips)
        find_btn = QPushButton("uhd_find_devices", self)
        find_btn.clicked.connect(self._on_connect)
        cl.addWidget(refresh)
        cl.addWidget(find_btn)
        cl.addStretch()
        lay.addWidget(ctrl, 1)
        disp = QGroupBox("Device info display", self)
        dl = QVBoxLayout(disp)
        self._conn_display = self._panel_label(
            "Connection state, serial, FPGA, find_devices output."
        )
        dl.addWidget(self._conn_display)
        lay.addWidget(disp, 2)
        return w

    def _make_verify_tab(self) -> QWidget:
        w = QWidget(self)
        lay = QHBoxLayout(w)
        ctrl = QGroupBox("RX Verify (X4_200)", self)
        cl = QVBoxLayout(ctrl)
        hint = QLabel("Probe master clock + device, then report UHD status.", self)
        hint.setWordWrap(True)
        hint.setStyleSheet("color:#666;font-size:11px;")
        cl.addWidget(hint)
        form = QFormLayout()
        self._verify_fc = QDoubleSpinBox(self)
        self._verify_fc.setRange(70e6, 6e9)
        self._verify_fc.setValue(2.44e9)
        self._verify_fc.setDecimals(0)
        self._verify_fc.setSuffix(" Hz")
        self._verify_gain = QDoubleSpinBox(self)
        self._verify_gain.setRange(0.0, 76.0)
        self._verify_gain.setValue(30.0)
        self._verify_gain.setSuffix(" dB")
        self._verify_fs = QDoubleSpinBox(self)
        self._verify_fs.setRange(1e6, 300e6)
        self._verify_fs.setValue(24.576e6)
        self._verify_fs.setDecimals(0)
        self._verify_fs.setSuffix(" Hz")
        form.addRow("Center freq", self._verify_fc)
        form.addRow("RX gain", self._verify_gain)
        form.addRow("Test sample rate", self._verify_fs)
        cl.addLayout(form)
        run = QPushButton("Run verify", self)
        run.clicked.connect(self._on_verify)
        cl.addWidget(run)
        cl.addStretch()
        lay.addWidget(ctrl, 1)

        disp = QGroupBox("Verify results", self)
        dl = QVBoxLayout(disp)
        self._verify_status = QLabel("Ready", self)
        self._verify_status.setAlignment(Qt.AlignCenter)
        self._verify_status.setMinimumHeight(42)
        self._verify_status.setStyleSheet(
            "QLabel{background:#e8e8e8;color:#333;font-size:16px;font-weight:700;"
            "border-radius:4px;padding:8px;}"
        )
        dl.addWidget(self._verify_status)
        metrics = QFrame(self)
        metrics.setStyleSheet("QFrame{background:#f7f7f7;border:1px solid #ccc;border-radius:4px;}")
        grid = QGridLayout(metrics)
        self._verify_fpga = QLabel("—", metrics)
        self._verify_mcr = QLabel("—", metrics)
        self._verify_maxfs = QLabel("—", metrics)
        self._verify_testfs = QLabel("—", metrics)
        self._verify_rx = QLabel("—", metrics)
        self._verify_power = QLabel("—", metrics)
        for lab in (
            self._verify_fpga,
            self._verify_mcr,
            self._verify_maxfs,
            self._verify_testfs,
            self._verify_rx,
            self._verify_power,
        ):
            lab.setStyleSheet(METRIC_VALUE)
        titles = [
            (0, 0, "FPGA image", self._verify_fpga),
            (0, 1, "Master clock", self._verify_mcr),
            (0, 2, "Device max fs", self._verify_maxfs),
            (2, 0, "Test fs (actual)", self._verify_testfs),
            (2, 1, "RX capture", self._verify_rx),
            (2, 2, "Mean power", self._verify_power),
        ]
        for r, c, title, value in titles:
            t = QLabel(title, metrics)
            t.setStyleSheet(METRIC_TITLE)
            grid.addWidget(t, r, c)
            grid.addWidget(value, r + 1, c)
        dl.addWidget(metrics)
        dl.addWidget(QLabel("Details", self))
        self._verify_detail = QPlainTextEdit(self)
        self._verify_detail.setReadOnly(True)
        dl.addWidget(self._verify_detail, 1)
        lay.addWidget(disp, 2)
        return w

    def _make_rx_rate_tab(self) -> QWidget:
        w = QWidget(self)
        lay = QHBoxLayout(w)
        ctrl = QGroupBox("Max RX rate (X410 master clock)", self)
        cl = QVBoxLayout(ctrl)
        self._rx_probe_only = QCheckBox("Probe only (read clock + UHD max, no streaming)", self)
        cl.addWidget(self._rx_probe_only)
        run = QPushButton("Measure max rate", self)
        run.clicked.connect(self._on_rx_rate)
        cl.addWidget(run)
        cl.addStretch()
        lay.addWidget(ctrl, 1)
        disp = QGroupBox("Rate display", self)
        dl = QVBoxLayout(disp)
        self._rx_display = self._panel_label("Master clock, UHD max rate, sustained Msps.")
        dl.addWidget(self._rx_display)
        lay.addWidget(disp, 2)
        return w

    def _make_spectrum_tab(self) -> QWidget:
        w = QWidget(self)
        outer = QVBoxLayout(w)
        outer.setContentsMargins(0, 0, 0, 0)

        transport = QGroupBox("Waterfall control", self)
        btn_row = QHBoxLayout(transport)
        self._start = QPushButton("Start waterfall", self)
        self._pause = QPushButton("Pause", self)
        self._stop = QPushButton("Stop", self)
        self._snap = QPushButton("Save snapshot", self)
        self._stop.setMinimumWidth(88)
        self._stop.setStyleSheet(
            "QPushButton{background:#c62828;color:white;font-weight:700;padding:6px 14px;}"
            "QPushButton:disabled{background:#d7d7d7;color:#777;}"
        )
        self._start.clicked.connect(self._on_start)
        self._pause.clicked.connect(self._on_pause)
        self._stop.clicked.connect(self._on_stop)
        self._snap.clicked.connect(self._on_snap)
        for b in (self._start, self._pause, self._stop, self._snap):
            btn_row.addWidget(b)
        btn_row.addStretch()
        outer.addWidget(transport)

        lay = QHBoxLayout()
        outer.addLayout(lay, 1)

        left = QWidget(self)
        left_l = QVBoxLayout(left)
        sweep = QGroupBox("Stitched sweep", self)
        sl = QVBoxLayout(sweep)
        start_sweep = QPushButton("Start sweep", self)
        stop_sweep = QPushButton("Stop sweep", self)
        start_sweep.clicked.connect(
            lambda: self._append_log("Stitched sweep is not used for live classification.")
        )
        stop_sweep.clicked.connect(self._on_stop)
        sl.addWidget(start_sweep)
        sl.addWidget(stop_sweep)
        left_l.addWidget(sweep)

        wf = QGroupBox("RFUAV Waterfall Live", self)
        wl = QVBoxLayout(wf)
        src_row = QHBoxLayout()
        src_row.addWidget(QLabel("Source:"))
        self._src_file = QRadioButton("IQ file", self)
        self._src_live = QRadioButton("Live SDR (X410)", self)
        self._src_live.setChecked(True)
        self._src_live.setToolTip("Live X410 capture via UHD, then energy + SNR boxes and ResNet classification")
        src_row.addWidget(self._src_file)
        src_row.addWidget(self._src_live)
        src_row.addStretch()
        wl.addLayout(src_row)
        self._src_file.toggled.connect(self._on_source_changed)
        self._src_live.toggled.connect(self._on_source_changed)

        self._iq_row_w = QWidget(self)
        iq_row = QHBoxLayout(self._iq_row_w)
        iq_row.setContentsMargins(0, 0, 0, 0)
        iq_row.addWidget(QLabel("IQ file:"))
        self._iq_edit = QLineEdit(self)
        iq0 = default_iq()
        if iq0:
            self._iq_edit.setText(str(iq0))
        self._iq_edit.setPlaceholderText("IQ_dataset/RFUAV/.../pack*_0-1s.iq")
        browse = QPushButton("Browse", self)
        browse.clicked.connect(self._browse_iq)
        iq_row.addWidget(self._iq_edit, 1)
        iq_row.addWidget(browse)
        wl.addWidget(self._iq_row_w)

        form = QFormLayout()
        self._fps = QDoubleSpinBox(self)
        self._fps.setRange(1.0, 30.0)
        self._fps.setValue(11.0)
        form.addRow("FPS:", self._fps)
        self._conf = QDoubleSpinBox(self)
        self._conf.setRange(0.0, 100.0)
        self._conf.setValue(30.0)
        form.addRow("Conf %:", self._conf)
        self._gap = QSpinBox(self)
        self._gap.setRange(16, 4096)
        self._gap.setValue(48)
        form.addRow("Scroll step (IQ file):", self._gap)
        self._hist = QSpinBox(self)
        self._hist.setRange(128, 2048)
        self._hist.setValue(384)
        form.addRow("History:", self._hist)
        self._infer_every = QSpinBox(self)
        self._infer_every.setRange(1, 10)
        self._infer_every.setValue(8)
        form.addRow("Infer every:", self._infer_every)
        self._fc = QDoubleSpinBox(self)
        self._fc.setRange(70e6, 6e9)
        self._fc.setValue(2.44e9)
        self._fc.setDecimals(0)
        self._fc.setSuffix(" Hz")
        form.addRow("Center freq (Live):", self._fc)
        self._gain = QDoubleSpinBox(self)
        self._gain.setRange(0.0, 76.0)
        self._gain.setValue(30.0)
        self._gain.setSuffix(" dB")
        form.addRow("RX gain (Live):", self._gain)
        self._fs = QDoubleSpinBox(self)
        self._fs.setRange(1e6, 300e6)
        self._fs.setValue(24.576e6)
        self._fs.setDecimals(0)
        self._fs.setSuffix(" Hz")
        form.addRow("Sample rate (Live):", self._fs)
        self._preset = QComboBox(self)
        self._preset.addItems(["Balanced", "Fast", "Custom"])
        form.addRow("Detect preset:", self._preset)
        wl.addLayout(form)

        mode_row = QHBoxLayout()
        mode_row.addWidget(QLabel("Mode:"))
        self._mode = QComboBox(self)
        self._mode.addItems(["single", "two_stage"])
        mode_row.addWidget(self._mode)
        self._detect = QCheckBox("Enable detection", self)
        self._detect.setChecked(True)
        mode_row.addWidget(self._detect)
        self._loop = QCheckBox("Loop IQ", self)
        self._loop.setChecked(True)
        mode_row.addWidget(self._loop)
        mode_row.addStretch()
        wl.addLayout(mode_row)
        left_l.addWidget(wf)

        gallery = QGroupBox("Detected signal spectrograms", self)
        gl = QVBoxLayout(gallery)
        self._detect_status = QLabel("Detection: idle", self)
        self._detect_status.setWordWrap(True)
        gl.addWidget(self._detect_status)
        self._capture_panel = DroneCapturePanel()
        gl.addWidget(self._capture_panel, 1)
        left_l.addWidget(gallery, 1)

        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setWidget(left)
        scroll.setMinimumWidth(320)
        lay.addWidget(scroll, 1)

        right = QGroupBox("Spectrum / waterfall display", self)
        rl = QVBoxLayout(right)
        self._wf_status = QLabel("Waterfall: idle", self)
        self._wf_status.setStyleSheet("color:#2e7d32;font-weight:600;")
        rl.addWidget(self._wf_status)
        self._display = FitImageLabel("RFUAV waterfall preview", self)
        self._display.setMinimumHeight(420)
        self._display.setMinimumWidth(640)
        self._display.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._display.setStyleSheet(WATERFALL_STYLE)
        rl.addWidget(self._display, 1)
        meta = QLabel(
            f"Weights: {CLA_WEIGHT.name}  |  CFG: {CFG_YAML.name}  |  DET: {DET_WEIGHT.name}",
            self,
        )
        meta.setStyleSheet("color:#666;font-size:11px;")
        rl.addWidget(meta)
        lay.addWidget(right, 2)
        self._set_running_ui(False)
        return w

    def _make_txrx_tab(self) -> QWidget:
        w = QWidget(self)
        lay = QHBoxLayout(w)
        ctrl = QGroupBox("TX/RX", self)
        cl = QVBoxLayout(ctrl)
        self._txrx_mode = QComboBox(self)
        self._txrx_mode.addItems(["run.py", "receive.py", "WIFI.py"])
        cl.addWidget(self._txrx_mode)
        start = QPushButton("Start", self)
        stop = QPushButton("Stop", self)
        start.clicked.connect(self._on_txrx_start)
        stop.clicked.connect(lambda: self._append_log("TX/RX stop requested."))
        cl.addWidget(start)
        cl.addWidget(stop)
        cl.addStretch()
        lay.addWidget(ctrl, 1)
        disp = QGroupBox("IQ display", self)
        dl = QVBoxLayout(disp)
        self._txrx_display = self._panel_label("Time-domain IQ, power stats.")
        dl.addWidget(self._txrx_display)
        lay.addWidget(disp, 2)
        return w

    def _make_tools_tab(self) -> QWidget:
        w = QWidget(self)
        lay = QHBoxLayout(w)
        ctrl = QGroupBox("Tools", self)
        cl = QVBoxLayout(ctrl)
        for text, slot in (
            ("Net setup", self._on_show_ips),
            ("FPGA images", self._on_fpga_images),
            ("Load FPGA", self._on_fpga_images),
            ("uhd_config_info", self._on_uhd_config),
            ("Open project", self._on_open_project),
        ):
            b = QPushButton(text, self)
            b.clicked.connect(slot)
            cl.addWidget(b)
        cl.addStretch()
        lay.addWidget(ctrl, 1)
        disp = QGroupBox("Tool output", self)
        dl = QVBoxLayout(disp)
        self._tools_display = self._panel_label("Shell output, FPGA progress.")
        dl.addWidget(self._tools_display)
        lay.addWidget(disp, 2)
        return w

    def _sync_dev_args_from_fields(self) -> None:
        args = (
            f"type=x4xx,mgmt_addr={self._mgmt_ip.text().strip()},"
            f"addr={self._ch0_ip.text().strip()},"
            f"second_addr={self._ch1_ip.text().strip()},"
            f"third_addr={self._ch2_ip.text().strip()},"
            f"fourth_addr={self._ch3_ip.text().strip()}"
        )
        self._dev_args.setText(args)
        self._append_log(f"dev_args updated: {args}")

    def _run_tool(self, program: str, args: list[str], target) -> None:
        if self._tool_proc.state() != QProcess.NotRunning:
            self._append_log("Another tool is still running.")
            return
        self._tool_target = target
        if isinstance(target, QLabel):
            target.setText(f"Running {program} ...")
        elif isinstance(target, QPlainTextEdit):
            target.setPlainText(f"Running {program} ...\n")
        self._tool_proc.setProcessEnvironment(_uhd_env())
        self._append_log(f"$ {program} {' '.join(args)}")
        self._tool_proc.start(program, args)

    def _on_tool_output(self) -> None:
        data = bytes(self._tool_proc.readAllStandardOutput()).decode("utf-8", "replace")
        data += bytes(self._tool_proc.readAllStandardError()).decode("utf-8", "replace")
        if not data:
            return
        self._append_log(data.rstrip())
        target = self._tool_target
        if isinstance(target, QLabel):
            prev = target.text()
            if prev.startswith("Running "):
                prev = ""
            target.setText((prev + data).strip())
        elif isinstance(target, QPlainTextEdit):
            target.appendPlainText(data.rstrip())

    def _on_tool_finished(self, code: int, _status) -> None:
        self._append_log(f"Tool finished, exit={code}")
        if self._tool_target is self._verify_detail:
            ok = code == 0
            self._verify_status.setText("PASS" if ok else "FAIL")
            self._verify_status.setStyleSheet(
                "QLabel{background:#1b4332;color:#95d5b2;font-size:16px;font-weight:700;"
                "border-radius:4px;padding:8px;}"
                if ok
                else "QLabel{background:#5c1a1a;color:#ffb4a2;font-size:16px;font-weight:700;"
                "border-radius:4px;padding:8px;}"
            )
            text = self._verify_detail.toPlainText()
            if "x410" in text.lower() or "X410" in text:
                self._verify_fpga.setText("see details")
                self._verify_rx.setText("probe ok" if ok else "probe failed")
            self._verify_testfs.setText(f"{self._verify_fs.value() / 1e6:.3f} Msps")

    def _on_show_ips(self) -> None:
        self._tabs.setCurrentIndex(0)
        self._run_tool("ipconfig", [], self._conn_display)

    def _on_ping(self) -> None:
        self._tabs.setCurrentIndex(0)
        host = self._ch0_ip.text().strip() or "192.168.10.2"
        self._run_tool("ping", ["-n", "2", "-w", "1000", host], self._conn_display)

    def _on_connect(self) -> None:
        self._tabs.setCurrentIndex(0)
        args = ["--args", self._dev_args.text().strip()]
        self._run_tool(os.path.join(UHD_BIN, "uhd_find_devices.exe"), args, self._conn_display)

    def _on_disconnect(self) -> None:
        self._append_log("Disconnected.")
        self.statusBar().showMessage("Disconnected", 3000)

    def _on_clear_log(self) -> None:
        self._log.clear()

    def _on_verify(self) -> None:
        self._tabs.setCurrentIndex(1)
        self._verify_status.setText("Running")
        args = ["--args", self._dev_args.text().strip()]
        self._run_tool(os.path.join(UHD_BIN, "uhd_usrp_probe.exe"), args, self._verify_detail)

    def _on_rx_rate(self) -> None:
        self._tabs.setCurrentIndex(2)
        args = ["--args", self._dev_args.text().strip()]
        self._run_tool(os.path.join(UHD_BIN, "uhd_usrp_probe.exe"), args, self._rx_display)

    def _on_txrx_start(self) -> None:
        self._tabs.setCurrentIndex(3)
        self._append_log("TX/RX live IQ uses Spectrum → Live SDR → Start waterfall.")
        self._txrx_display.setText("Use the Spectrum tab for live IQ waterfall and classification.")

    def _on_fpga_images(self) -> None:
        self._tabs.setCurrentIndex(5)
        self._run_tool(os.path.join(UHD_BIN, "uhd_image_loader.exe"), ["--help"], self._tools_display)

    def _on_uhd_config(self) -> None:
        self._tabs.setCurrentIndex(5)
        self._run_tool(os.path.join(UHD_BIN, "uhd_config_info.exe"), ["--version"], self._tools_display)

    def _on_open_project(self) -> None:
        self._tabs.setCurrentIndex(5)
        root = str(CLA_WEIGHT.parents[3])
        self._tools_display.setText(root)
        self._append_log(f"Project: {root}")

    def _browse_iq(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Select IQ file", self._iq_edit.text() or str(default_iq() or ""),
            "IQ files (*.iq);;All (*.*)",
        )
        if path:
            self._iq_edit.setText(path)

    def _on_source_changed(self, _checked: bool = False) -> None:
        live = self._src_live.isChecked()
        running = self._bridge.is_running
        self._iq_edit.setEnabled((not live) and (not running))
        self._iq_row_w.setVisible(not live)
        self._fc.setEnabled(live and (not running))
        self._gain.setEnabled(live and (not running))
        self._fs.setEnabled(live and (not running))
        self._loop.setEnabled((not live) and (not running))
        self._loop.setVisible(not live)

    def _on_start(self) -> None:
        live = self._src_live.isChecked()
        iq = self._iq_edit.text().strip()
        if (not live) and (not iq):
            QMessageBox.warning(self, "IQ required", "Please select an IQ file.")
            return
        if not CLA_WEIGHT.is_file():
            QMessageBox.critical(
                self, "Weights missing",
                f"Missing classifier weights:\n{CLA_WEIGHT}\nRun: python tools/download_rfuav_weights.py",
            )
            return
        if not DET_WEIGHT.is_file():
            QMessageBox.critical(
                self, "Weights missing",
                f"Missing detector weights:\n{DET_WEIGHT}\nRun: python tools/download_rfuav_weights.py",
            )
            return
        self._use_drone_capture = False
        self._capture_panel.clear_gallery()
        params = WaterfallParams(
            iq_path=iq,
            mode=self._mode.currentText(),
            source="live" if live else "file",
            detect=self._detect.isChecked(),
            loop=self._loop.isChecked() and (not live),
            fps=float(self._fps.value()),
            conf_threshold=float(self._conf.value()),
            frame_gap=int(self._gap.value()),
            time_scale=int(self._hist.value()),
            infer_every=int(self._infer_every.value()),
            bbox_percentile=68 if self._preset.currentIndex() == 1 else 65,
            device="cpu",
            recog_mode="three_track",
            box_source="energy",
            dev_args=self._dev_args.text().strip(),
            center_freq_hz=float(self._fc.value()),
            rx_gain_db=float(self._gain.value()),
            sample_rate_hz=float(self._fs.value()),
        )
        self._paused = False
        self._pause.setText("Pause")
        self._set_running_ui(True)
        self._tabs.setCurrentIndex(3)
        self.statusBar().showMessage("RFUAV waterfall running")
        if live:
            self._append_log("Starting X410 live waterfall (energy + SNR)...")
            self._append_log(f"  dev_args: {params.dev_args}")
            self._append_log(
                f"  fc={params.center_freq_hz / 1e6:.2f} MHz  "
                f"gain={params.rx_gain_db:.1f} dB  fs={params.sample_rate_hz / 1e6:.3f} Msps"
            )
        else:
            self._append_log("Starting IQ-file waterfall (energy + SNR)...")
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
        self._stop.setEnabled(True)
        self._stop.setToolTip("Stop waterfall" if running else "Waterfall is idle")
        self._snap.setEnabled(running)
        self._src_live.setEnabled(not running)
        self._src_file.setEnabled(not running)
        self._on_source_changed()

    def _on_finished(self, _ok: bool) -> None:
        self._set_running_ui(False)
        self._paused = False
        self._pause.setText("Pause")
        self._wf_status.setText("Waterfall: idle")
        self.statusBar().showMessage("Waterfall stopped", 4000)

    def _append_log(self, text: str) -> None:
        stamp = datetime.now().strftime("%H:%M:%S")
        self._log.appendPlainText(f"[{stamp}] {text.rstrip()}")

    def _on_log(self, msg: str) -> None:
        self._append_log(msg)

    def _on_frame(self, pix: QPixmap) -> None:
        self._display.set_image(pix)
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
        elif src in ("identity", "track", "three_track"):
            prefix = f"{src} "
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
        if self._tool_proc.state() != QProcess.NotRunning:
            self._tool_proc.kill()
        super().closeEvent(event)
