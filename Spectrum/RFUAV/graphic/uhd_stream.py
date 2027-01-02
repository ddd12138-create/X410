"""USRP live IQ capture into a RingBufferSource.

Windows Spectrum uses the installed UHD C++ tools when the Python API is
missing or mismatched with uhd.dll. Python UHD is used when it imports cleanly.
"""

from __future__ import annotations

import os
import socket
import subprocess
import threading
import time
from pathlib import Path
from typing import Optional

import numpy as np

from graphic.StreamingWaterfall import RingBufferSource

uhd = None
if os.name != "nt" or os.environ.get("SPECTRUM_USE_PYUHD", "").strip() == "1":
    try:
        import uhd as _uhd
        uhd = _uhd
    except Exception:
        uhd = None


DEFAULT_DEV_ARGS = (
    "type=x4xx,mgmt_addr=192.168.50.2,"
    "addr=192.168.10.2,second_addr=192.168.11.2,"
    "third_addr=192.168.12.2,fourth_addr=192.168.13.2"
)
UHD_BIN = Path(r"C:\Program Files\UHD\bin")
UHD_UDP_EXE = Path(r"C:\Program Files\UHD\lib\uhd\examples\rx_samples_to_udp.exe")
UHD_UDP_WORKER = Path(__file__).resolve().parent / "uhd_udp_capture.py"
# Matching UHD 4.9 Python API. Anaconda wheels on this PC are a different UHD.
DEFAULT_UHD_PYTHON = Path(r"D:\USRP\pycharm-venv\Scripts\python.exe")
# Keep ~0.8 s at 25 Msps, ~0.2 s at 100 Msps. Recognition only needs ~0.1 s.
DEFAULT_RING_SAMPLES = 20_000_000


def _uhd_env() -> dict:
    env = os.environ.copy()
    if UHD_BIN.is_dir():
        env["PATH"] = str(UHD_BIN) + os.pathsep + env.get("PATH", "")
    return env


def uhd_python_exe() -> Optional[Path]:
    """Python that can import the installed UHD 4.9 API, if present."""
    override = os.environ.get("SPECTRUM_UHD_PYTHON", "").strip()
    candidates = []
    if override:
        candidates.append(Path(override))
    candidates.append(DEFAULT_UHD_PYTHON)
    if not UHD_UDP_WORKER.is_file():
        return None
    for path in candidates:
        if path.is_file():
            return path
    return None


def python_uhd_available() -> bool:
    if uhd is None:
        return False
    # Windows Python wheels currently ship 4.10/4.11 bindings, while this PC has
    # UHD 4.9. Prefer the matching C++ tools unless the user forces Python UHD.
    if os.name == "nt" and os.environ.get("SPECTRUM_USE_PYUHD", "").strip() != "1":
        return False
    return hasattr(uhd, "usrp")


class UHDStream:
    """Continuous RX from USRP into a RingBufferSource via Python UHD."""

    backend = "python-uhd"

    def __init__(
        self,
        dev_args: str = DEFAULT_DEV_ARGS,
        center_freq: float = 2.44e9,
        sample_rate: float = 24.576e6,
        gain: float = 30.0,
        clock_ref: str = "",
        chunk_size: int = 8192,
        buffer_capacity: int = DEFAULT_RING_SAMPLES,
    ):
        if not python_uhd_available():
            raise RuntimeError("uhd Python module not usable")
        self.dev_args = dev_args
        self.center_freq = float(center_freq)
        self.sample_rate = float(sample_rate)
        self.gain = float(gain)
        self.clock_ref = (clock_ref or "").strip()
        self.chunk_size = int(chunk_size)
        self.ring = RingBufferSource(buffer_capacity)
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._usrp = None
        self._streamer = None
        self.actual_sample_rate = 0.0
        self.actual_center_freq = 0.0
        self.last_error = ""

    def start(self):
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._usrp = uhd.usrp.MultiUSRP(self.dev_args)
        if self.clock_ref:
            try:
                self._usrp.set_clock_source(self.clock_ref)
            except Exception as exc:
                self.last_error = "clock source %s: %s" % (self.clock_ref, exc)
        self._usrp.set_rx_rate(self.sample_rate)
        self.actual_sample_rate = float(self._usrp.get_rx_rate())
        self._usrp.set_rx_freq(uhd.types.TuneRequest(self.center_freq))
        self.actual_center_freq = float(self._usrp.get_rx_freq())
        self._usrp.set_rx_gain(self.gain)
        st = uhd.usrp.StreamArgs("fc32", "sc16")
        self._streamer = self._usrp.get_rx_stream(st)
        cmd = uhd.types.StreamCMD(uhd.types.StreamMode.start_cont)
        cmd.stream_now = True
        self._streamer.issue_stream_cmd(cmd)
        self._thread = threading.Thread(target=self._recv_loop, daemon=True, name="uhd-rx")
        self._thread.start()

    def _recv_loop(self):
        md = uhd.types.RXMetadata()
        buf = np.zeros(self.chunk_size, dtype=np.complex64)
        while not self._stop.is_set():
            n = self._streamer.recv(buf, md, timeout=1.0)
            if n > 0:
                self.ring.append(buf[:n])
            elif md.error_code != uhd.types.RXMetadataErrorCode.none:
                time.sleep(0.01)

    def stop(self):
        self._stop.set()
        if self._streamer is not None:
            try:
                cmd = uhd.types.StreamCMD(uhd.types.StreamMode.stop_cont)
                self._streamer.issue_stream_cmd(cmd)
            except Exception:
                pass
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None

    def alive(self) -> bool:
        return bool(self._thread and self._thread.is_alive() and not self._stop.is_set())

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *args):
        self.stop()


class UhdUdpStream:
    """Continuous RX using UHD C++ rx_samples_to_udp -> local UDP -> ring buffer."""

    backend = "uhd-udp"

    def __init__(
        self,
        dev_args: str = DEFAULT_DEV_ARGS,
        center_freq: float = 2.44e9,
        sample_rate: float = 24.576e6,
        gain: float = 30.0,
        clock_ref: str = "",
        buffer_capacity: int = DEFAULT_RING_SAMPLES,
        exe: Optional[Path] = None,
    ):
        self.dev_args = dev_args or DEFAULT_DEV_ARGS
        self.center_freq = float(center_freq)
        self.sample_rate = float(sample_rate)
        self.gain = float(gain)
        self.clock_ref = (clock_ref or "").strip()
        self.ring = RingBufferSource(buffer_capacity)
        self.exe = Path(exe) if exe else UHD_UDP_EXE
        self.actual_sample_rate = float(sample_rate)
        self.actual_center_freq = float(center_freq)
        self.last_error = ""
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._proc: Optional[subprocess.Popen] = None
        self._sock: Optional[socket.socket] = None
        self._log_thread: Optional[threading.Thread] = None
        self._watch_thread: Optional[threading.Thread] = None
        self._stderr_tail = []
        self._port = 0
        self._restart_count = 0
        self._proc_lock = threading.Lock()

    def start(self):
        if self._thread and self._thread.is_alive():
            return
        if uhd_python_exe() is None and not self.exe.is_file():
            raise RuntimeError("UHD rx_samples_to_udp not found: %s" % self.exe)
        last_err = None
        for attempt in range(1, 5):
            try:
                self._start_once()
                return
            except Exception as exc:
                last_err = exc
                self.stop()
                time.sleep(0.4 * attempt)
        raise RuntimeError(str(last_err) if last_err else "UHD UDP capture failed")

    def _spawn_proc(self):
        if self._stop.is_set():
            return None
        py = uhd_python_exe()
        if py is not None:
            cmd = [
                str(py),
                "-u",
                str(UHD_UDP_WORKER),
                "--args",
                self.dev_args,
                "--rate",
                str(self.sample_rate),
                "--freq",
                str(self.center_freq),
                "--gain",
                str(self.gain),
                "--addr",
                "127.0.0.1",
                "--port",
                str(self._port),
                "--nsamps",
                "1000000000000",
            ]
        else:
            cmd = [
                str(self.exe),
                "--args",
                self.dev_args,
                "--rate",
                str(self.sample_rate),
                "--freq",
                str(self.center_freq),
                "--gain",
                str(self.gain),
                "--addr",
                "127.0.0.1",
                "--port",
                str(self._port),
                "--nsamps",
                "1000000000000",
            ]
        if self.clock_ref:
            cmd.extend(["--ref", self.clock_ref])
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=_uhd_env(),
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        with self._proc_lock:
            if self._stop.is_set():
                try:
                    proc.terminate()
                except Exception:
                    pass
                return None
            self._proc = proc
        log_thread = threading.Thread(
            target=self._drain_logs, args=(proc,), daemon=True, name="uhd-udp-log"
        )
        self._log_thread = log_thread
        log_thread.start()
        return proc

    def _watch_proc(self):
        """rx_samples_to_udp exits on overflow (0x8). Respawn onto the same UDP port."""
        while not self._stop.is_set():
            proc = self._proc
            if proc is None:
                time.sleep(0.05)
                continue
            rc = proc.poll()
            if rc is None:
                time.sleep(0.05)
                continue
            if self._stop.is_set():
                break
            self._restart_count += 1
            self.last_error = "UHD UDP process exited rc=%s; restart %d" % (
                rc,
                self._restart_count,
            )
            # X410 stays claimed for a short time after rx_samples_to_udp exits.
            # Respawning immediately can crash the next process (0xC0000374).
            time.sleep(2.5 if rc == 0 else 3.5)
            if self._stop.is_set():
                break
            try:
                self._spawn_proc()
            except Exception as exc:
                self.last_error = "UHD UDP restart failed: %s" % exc
                time.sleep(0.8)

    def _start_once(self):
        self._stop.clear()
        self._stderr_tail = []
        self._restart_count = 0
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 32 * 1024 * 1024)
        sock.bind(("127.0.0.1", 0))
        sock.settimeout(0.25)
        self._port = int(sock.getsockname()[1])
        self._sock = sock
        self._thread = threading.Thread(target=self._recv_loop, daemon=True, name="uhd-udp-rx")
        self._thread.start()
        self._spawn_proc()
        self._watch_thread = threading.Thread(
            target=self._watch_proc, daemon=True, name="uhd-udp-watch"
        )
        self._watch_thread.start()

        deadline = time.time() + 24.0
        while time.time() < deadline:
            if self.ring.num_samples > 0:
                time.sleep(0.35)
                self._parse_actuals()
                return
            time.sleep(0.05)
        self._parse_actuals()
        if self.ring.num_samples <= 0:
            raise RuntimeError(
                "UHD UDP capture produced no samples: %s"
                % (" | ".join(self._stderr_tail[-8:]) or "timeout")
            )

    def _drain_logs(self, proc=None):
        if proc is None:
            proc = self._proc
        if proc is None or proc.stdout is None:
            return
        try:
            for line in proc.stdout:
                text = (line or "").strip()
                if not text:
                    continue
                self._stderr_tail.append(text)
                if len(self._stderr_tail) > 40:
                    self._stderr_tail = self._stderr_tail[-40:]
        except Exception:
            pass

    def _parse_actuals(self):
        for line in self._stderr_tail:
            low = line.lower()
            if "actual rx rate" in low or "actual rate is" in low:
                num = _last_float(line)
                if num:
                    # Printed as Msps / MHz in the UHD example.
                    self.actual_sample_rate = num * 1e6 if num < 1000 else num
            elif "actual rx freq" in low:
                num = _last_float(line)
                if num:
                    self.actual_center_freq = num * 1e6 if num < 10000 else num

    def _recv_loop(self):
        sock = self._sock
        if sock is None:
            return
        while not self._stop.is_set():
            try:
                payload, _addr = sock.recvfrom(65536)
            except socket.timeout:
                # Process may be restarting after overflow; keep the socket open.
                continue
            except OSError:
                break
            if not payload:
                continue
            nbytes = len(payload) - (len(payload) % 8)
            if nbytes < 8:
                continue
            # rx_samples_to_udp sends interleaved fc32, which is complex64 layout.
            samples = np.frombuffer(payload, dtype="<c8", count=nbytes // 8)
            self.ring.append(samples)

    def stop(self):
        self._stop.set()
        if self._watch_thread is not None:
            self._watch_thread.join(timeout=2.0)
            self._watch_thread = None
        proc = self._proc
        if proc is not None and proc.poll() is None:
            if proc.stdin is not None:
                try:
                    proc.stdin.write("stop\n")
                    proc.stdin.flush()
                    proc.stdin.close()
                except Exception:
                    pass
                try:
                    proc.wait(timeout=3.0)
                except Exception:
                    pass
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except Exception:
                proc.kill()
        if self._sock is not None:
            try:
                self._sock.close()
            except Exception:
                pass
            self._sock = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        self._proc = None

    def alive(self) -> bool:
        if self._stop.is_set():
            return False
        if self._thread is None or not self._thread.is_alive():
            return False
        # Overflow restarts are handled by the watchdog; capture is alive while
        # the UDP receiver is running and stop has not been requested.
        return True

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *args):
        self.stop()


def _last_float(text: str) -> Optional[float]:
    token = ""
    last = None
    for ch in text:
        if ch.isdigit() or ch in ".-+eE":
            token += ch
            continue
        if token:
            try:
                last = float(token)
            except ValueError:
                pass
            token = ""
    if token:
        try:
            last = float(token)
        except ValueError:
            pass
    return last


def open_live_stream(
    dev_args: str = DEFAULT_DEV_ARGS,
    center_freq: float = 2.44e9,
    sample_rate: float = 24.576e6,
    gain: float = 30.0,
    clock_ref: str = "",
    prefer_python: bool = True,
):
    """Open the best available live capture backend."""
    errors = []
    if prefer_python and python_uhd_available():
        try:
            stream = UHDStream(
                dev_args=dev_args,
                center_freq=center_freq,
                sample_rate=sample_rate,
                gain=gain,
                clock_ref=clock_ref,
            )
            stream.start()
            return stream
        except Exception as exc:
            errors.append("python-uhd: %s" % exc)
    try:
        stream = UhdUdpStream(
            dev_args=dev_args,
            center_freq=center_freq,
            sample_rate=sample_rate,
            gain=gain,
            clock_ref=clock_ref,
        )
        stream.start()
        return stream
    except Exception as exc:
        errors.append("uhd-udp: %s" % exc)
        raise RuntimeError("Live X410 capture failed: " + " ; ".join(errors))
