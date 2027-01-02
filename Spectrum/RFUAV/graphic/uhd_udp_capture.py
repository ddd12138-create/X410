#!/usr/bin/env python3
"""Continuous X410 RX -> localhost UDP, with a clean stream stop.

rx_samples_to_udp exits on the first overflow and ignores send errors, so the
Spectrum bridge had to TerminateProcess it. That left the RFNoC graph dirty:
the next start hit MPM/flush timeouts, overflowed immediately, and only the
watchdog respawn produced samples (~19 s). This worker uses the matching
UHD 4.9 Python API, keeps streaming across overflow, and stops on stdin.
"""
from __future__ import annotations

import argparse
import os
import socket
import sys
import threading
import time

UHD_BIN = r"C:\Program Files\UHD\bin"
if os.path.isdir(UHD_BIN):
    os.environ["PATH"] = UHD_BIN + os.pathsep + os.environ.get("PATH", "")

import numpy as np
import uhd


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--args", default="")
    ap.add_argument("--rate", type=float, default=24.576e6)
    ap.add_argument("--freq", type=float, default=2.44e9)
    ap.add_argument("--gain", type=float, default=30.0)
    ap.add_argument("--addr", default="127.0.0.1")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--nsamps", type=float, default=1e12)
    ap.add_argument("--ref", default="")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    stop = threading.Event()

    def _stdin_pump():
        try:
            for line in sys.stdin:
                if (line or "").strip().lower() in ("stop", "quit", "exit"):
                    break
        except Exception:
            pass
        stop.set()

    threading.Thread(target=_stdin_pump, daemon=True).start()

    print("Creating the usrp device with: %s..." % args.args, flush=True)
    usrp = uhd.usrp.MultiUSRP(args.args)
    if args.ref:
        usrp.set_clock_source(args.ref)
    print("Setting RX Rate: %f Msps..." % (args.rate / 1e6), flush=True)
    usrp.set_rx_rate(args.rate)
    actual_rate = float(usrp.get_rx_rate())
    print("Actual RX Rate: %f Msps..." % (actual_rate / 1e6), flush=True)
    print("Setting RX Freq: %f MHz..." % (args.freq / 1e6), flush=True)
    usrp.set_rx_freq(uhd.types.TuneRequest(args.freq))
    actual_freq = float(usrp.get_rx_freq())
    print("Actual RX Freq: %f MHz..." % (actual_freq / 1e6), flush=True)
    print("Setting RX Gain: %f dB..." % args.gain, flush=True)
    usrp.set_rx_gain(args.gain)
    print("Actual RX Gain: %f dB..." % float(usrp.get_rx_gain()), flush=True)

    names = list(usrp.get_rx_sensor_names(0))
    if "lo_locked" in names:
        locked = usrp.get_rx_sensor("lo_locked", 0)
        locked_txt = "true" if bool(locked.to_bool()) else "false"
        print("Checking RX: lo_locked: %s ..." % locked_txt, flush=True)

    streamer = usrp.get_rx_stream(uhd.usrp.StreamArgs("fc32", "sc16"))
    max_samps = int(streamer.get_max_num_samps())
    buf = np.zeros(max_samps, dtype=np.complex64)
    md = uhd.types.RXMetadata()
    cmd = uhd.types.StreamCMD(uhd.types.StreamMode.start_cont)
    cmd.stream_now = True
    streamer.issue_stream_cmd(cmd)

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.connect((args.addr, int(args.port)))
    overflow_code = uhd.types.RXMetadataErrorCode.overflow
    timeout_code = uhd.types.RXMetadataErrorCode.timeout
    none_code = uhd.types.RXMetadataErrorCode.none
    nsamps_limit = int(args.nsamps) if args.nsamps > 0 else 0
    sent = 0
    try:
        while not stop.is_set():
            if nsamps_limit and sent >= nsamps_limit:
                break
            n = int(streamer.recv(buf, md, 0.2))
            if stop.is_set():
                break
            if n > 0:
                sock.send(buf[:n].tobytes())
                sent += n
                continue
            err = md.error_code
            if err in (none_code, timeout_code, overflow_code):
                if err == overflow_code:
                    print("O", flush=True)
                continue
            print("Got error code %s, continuing..." % err, flush=True)
    finally:
        try:
            streamer.issue_stream_cmd(uhd.types.StreamCMD(uhd.types.StreamMode.stop_cont))
        except Exception:
            pass
        t_drain = time.time() + 0.3
        while time.time() < t_drain:
            try:
                streamer.recv(buf, md, 0.05)
            except Exception:
                break
        try:
            sock.close()
        except Exception:
            pass
        print("Done!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
