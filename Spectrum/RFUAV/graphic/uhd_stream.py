"""USRP UHD live IQ capture with ring buffer for streaming waterfall."""

from __future__ import annotations

import threading
import time
from typing import Optional

import numpy as np

from graphic.StreamingWaterfall import RingBufferSource

try:
    import uhd
except ImportError:
    uhd = None


class UHDStream:
    """Continuous RX from USRP into a RingBufferSource."""

    def __init__(
        self,
        dev_args: str = (
            "type=x4xx,mgmt_addr=192.168.50.2,"
            "addr=192.168.10.2,second_addr=192.168.11.2,"
            "third_addr=192.168.12.2,fourth_addr=192.168.13.2"
        ),
        center_freq: float = 2.44e9,
        sample_rate: float = 100e6,
        gain: float = 30.0,
        chunk_size: int = 4096,
        buffer_capacity: int = 50_000_000,
    ):
        if uhd is None:
            raise RuntimeError("uhd Python module not installed; install UHD with Python bindings")
        self.dev_args = dev_args
        self.center_freq = center_freq
        self.sample_rate = sample_rate
        self.gain = gain
        self.chunk_size = chunk_size
        self.ring = RingBufferSource(buffer_capacity)
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._usrp = None
        self._streamer = None
        self.actual_sample_rate = 0.0

    def start(self):
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._usrp = uhd.usrp.MultiUSRP(self.dev_args)
        self._usrp.set_rx_rate(self.sample_rate)
        self.actual_sample_rate = float(self._usrp.get_rx_rate())
        self._usrp.set_rx_freq(uhd.libpyuhd.types.tune_request(self.center_freq))
        self._usrp.set_rx_gain(self.gain)
        st = uhd.usrp.StreamArgs("fc32", "sc16")
        self._streamer = self._usrp.get_rx_stream(st)
        cmd = uhd.types.StreamCMD(uhd.types.StreamMode.start_cont)
        cmd.stream_now = True
        self._streamer.issue_stream_cmd(cmd)
        self._thread = threading.Thread(target=self._recv_loop, daemon=True)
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

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *args):
        self.stop()
