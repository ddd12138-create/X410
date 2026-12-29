#!/usr/bin/env python3
"""
X410 多通道采样率对比测试（面向无人机射频接收等场景）

说明:
  - 此前 x410_samplerate_test.py 默认 --channels 0，是【单通道】测试
  - 同时开更多 RX 通道，【每通道采样率通常不会变高】，反而更容易因总吞吐上升而降低
  - TwinRX: 单通道最高可设 200 Msps；同板双通道时官方建议每路约 ≤100 Msps
  - 你的机器有 4 路 TwinRX (ch0..ch3)

本脚本对比 1 / 2 / 4 通道在若干候选采样率下的稳定性。

示例:
  python x410_multichannel_rate_test.py
  python x410_multichannel_rate_test.py --rates 25e6,50e6,66.666666e6,100e6
  python x410_multichannel_rate_test.py --channel-sets 1,2,4
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

DEFAULT_IMAGES_DIRS = [
    Path(r"C:\Program Files\UHD\share\uhd\images"),
    Path(r"C:\Users\admin\Desktop\X410\uhd_images"),
]

DEFAULT_RATES = [25e6, 50e6, 66.666666e6, 100e6]


def ensure_images_dir() -> Path | None:
    cur = os.environ.get("UHD_IMAGES_DIR")
    cands = ([Path(cur)] if cur else []) + DEFAULT_IMAGES_DIRS
    for d in cands:
        if (d / "usrp_x310_fpga_HG.lvbitx").is_file():
            os.environ["UHD_IMAGES_DIR"] = str(d)
            return d
    return None


def parse_floats(text: str) -> list[float]:
    return [float(x.strip()) for x in text.split(",") if x.strip()]


def parse_ints(text: str) -> list[int]:
    return [int(x.strip()) for x in text.split(",") if x.strip()]


def fmt_rate(hz: float | None) -> str:
    if hz is None:
        return "-"
    if hz >= 1e6:
        return f"{hz/1e6:.6g} Msps"
    if hz >= 1e3:
        return f"{hz/1e3:.6g} ksps"
    return f"{hz:.6g} sps"


def measure_config(
    uhd,
    usrp,
    rate: float,
    freq: float,
    gain: float,
    channels: list[int],
    duration_s: float,
    settle_s: float,
) -> dict:
    out = {
        "nchan": len(channels),
        "channels": list(channels),
        "requested": rate,
        "actual_set": None,
        "measured_per_ch": None,
        "agg_samples_per_s": None,
        "agg_MBps_sc16": None,
        "overflows": 0,
        "device_ok": False,
        "host_ok": False,
        "ok": False,
        "error": "",
    }
    try:
        for ch in channels:
            usrp.set_rx_rate(rate, ch)
        time.sleep(settle_s)
        actual = float(usrp.get_rx_rate(channels[0]))
        out["actual_set"] = actual
        out["device_ok"] = abs(actual - rate) / max(rate, 1.0) < 0.02

        for ch in channels:
            try:
                usrp.set_rx_freq(uhd.types.TuneRequest(freq), ch)
            except Exception:
                usrp.set_rx_freq(freq, ch)
            usrp.set_rx_gain(gain, ch)
            # TwinRX: prefer RX2 if available (often SMA labeled); keep default if fails
            try:
                ants = list(usrp.get_rx_antennas(ch))
                if "RX2" in ants:
                    usrp.set_rx_antenna("RX2", ch)
                elif ants:
                    usrp.set_rx_antenna(ants[0], ch)
            except Exception:
                pass

        st = uhd.usrp.StreamArgs("sc16", "sc16")
        st.channels = list(channels)
        rx = usrp.get_rx_stream(st)
        mtu = max(int(rx.get_max_num_samps()), 1024)
        nchan = len(channels)
        # sc16 interleaved I/Q
        buff = np.zeros((nchan, mtu * 2), dtype=np.int16)
        md = uhd.types.RXMetadata()

        # num_samps is per-channel in UHD stream command
        total = max(int(actual * duration_s), mtu)
        total = (total // mtu) * mtu
        if total < mtu:
            total = mtu

        # 多通道不能 stream_now，必须用未来时间戳对齐启动
        try:
            usrp.set_time_now(uhd.types.TimeSpec(0.0))
        except Exception:
            pass
        time.sleep(0.05)

        cmd = uhd.types.StreamCMD(uhd.types.StreamMode.num_done)
        cmd.num_samps = total
        if nchan == 1:
            cmd.stream_now = True
        else:
            cmd.stream_now = False
            cmd.time_spec = usrp.get_time_now() + uhd.types.TimeSpec(0.2)
        rx.issue_stream_cmd(cmd)

        got = 0
        n_ovf = 0
        n_other = 0
        # 等到真正开始出数再计时（多通道有 0.2s 延迟）
        started = False
        t0 = None
        hard = time.perf_counter() + max(duration_s * 3.0, duration_s + 3.0)
        try:
            while got < total and time.perf_counter() < hard:
                n = int(rx.recv(buff, md, timeout=1.0))
                if md.error_code == uhd.types.RXMetadataErrorCode.timeout:
                    continue
                if md.error_code == uhd.types.RXMetadataErrorCode.overflow:
                    n_ovf += 1
                    if n > 0:
                        if not started:
                            t0 = time.perf_counter()
                            started = True
                        got += n
                    continue
                if md.error_code != uhd.types.RXMetadataErrorCode.none:
                    n_other += 1
                    continue
                if n > 0:
                    if not started:
                        t0 = time.perf_counter()
                        started = True
                    got += n
        finally:
            try:
                rx.issue_stream_cmd(uhd.types.StreamCMD(uhd.types.StreamMode.stop_cont))
            except Exception:
                pass

        if t0 is None:
            elapsed = 1e-9
            measured = 0.0
        else:
            elapsed = max(time.perf_counter() - t0, 1e-9)
            measured = got / elapsed
        # aggregate: all channels stream in lockstep; wire load ~ nchan * rate * 4 (sc16)
        agg = measured * nchan
        out.update(
            {
                "measured_per_ch": measured,
                "agg_samples_per_s": agg,
                "agg_MBps_sc16": agg * 4 / 1e6,
                "overflows": n_ovf,
            }
        )
        expected_t = total / max(actual, 1.0)
        time_err = abs(elapsed - expected_t) / max(expected_t, 1e-9) if started else 1.0
        out["host_ok"] = (
            started and got >= total and n_ovf == 0 and n_other == 0 and time_err < 0.25
        )
        out["ok"] = bool(out["device_ok"] and out["host_ok"])
        if not out["device_ok"]:
            out["error"] = "rate_not_applied"
        elif not started:
            out["error"] = "no_samples"
        elif n_ovf:
            out["error"] = "overflow"
        elif got < total:
            out["error"] = f"short({got}/{total})"
        elif time_err >= 0.25:
            out["error"] = f"timing({time_err*100:.0f}%)"
    except Exception as exc:  # noqa: BLE001
        out["error"] = str(exc)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="X410 multi-channel sample-rate compare")
    parser.add_argument("--args", default="type=x300,resource=RIO0")
    parser.add_argument("--clock-source", default="external", choices=("external", "internal", "gpsdo"))
    parser.add_argument("--rates", default="", help="逗号分隔；默认 25/50/66.67/100 Msps")
    parser.add_argument(
        "--channel-sets",
        default="1,2,4",
        help="测试通道数集合，如 1,2,4（会取前 N 个通道 0..N-1）",
    )
    parser.add_argument("--freq", type=float, default=100e6)
    parser.add_argument("--gain", type=float, default=20.0)
    parser.add_argument("--duration", type=float, default=0.8)
    parser.add_argument("--settle", type=float, default=0.15)
    args = parser.parse_args()

    ensure_images_dir()
    rates = parse_floats(args.rates) if args.rates.strip() else list(DEFAULT_RATES)
    nsets = parse_ints(args.channel_sets)

    print("=" * 86)
    print("X410 多通道采样率对比")
    print("=" * 86)
    print(
        "要点: 增加通道数不会提高每通道采样率；总数据量 ≈ 通道数 × 采样率 × 4 Byte(sc16)。\n"
        "无人机接收若只需监视单个频段，优先单通道较高速率；\n"
        "若要同时看上行/下行或多个频点，用多通道，但每路速率通常要降。"
    )

    import uhd

    usrp = uhd.usrp.MultiUSRP(args.args)
    if args.clock_source in usrp.get_clock_sources(0):
        usrp.set_clock_source(args.clock_source)

    n_avail = usrp.get_rx_num_channels()
    print(f"mboard={usrp.get_mboard_name()}  rx_channels={n_avail}")
    for i in range(n_avail):
        print(f"  ch{i}: {usrp.get_rx_subdev_name(i)}")
    try:
        print(f"ref_locked={usrp.get_mboard_sensor('ref_locked')}")
    except Exception:
        pass

    header = (
        f"{'ch':>3} {'req':<10} {'actual':<10} {'meas/ch':<10} "
        f"{'aggMB/s':>8} {'dev':<3} {'host':<4} {'ovf':>3} PASS note"
    )
    print("\n" + header)
    print("-" * len(header))

    rows = []
    for nch in nsets:
        if nch > n_avail:
            print(f"跳过 {nch} 通道: 设备只有 {n_avail} 路 RX")
            continue
        channels = list(range(nch))
        for rate in rates:
            r = measure_config(
                uhd,
                usrp,
                rate=rate,
                freq=args.freq,
                gain=args.gain,
                channels=channels,
                duration_s=args.duration,
                settle_s=args.settle,
            )
            rows.append(r)
            print(
                f"{r['nchan']:>3} {fmt_rate(r['requested']):<10} {fmt_rate(r['actual_set']):<10} "
                f"{fmt_rate(r['measured_per_ch']):<10} "
                f"{(r['agg_MBps_sc16'] or 0):>8.1f} "
                f"{'Y' if r['device_ok'] else 'N':<3} "
                f"{'Y' if r['host_ok'] else 'N':<4} "
                f"{r['overflows']:>3} "
                f"{'YES' if r['ok'] else 'NO':<4} {r['error']}"
            )

    print("-" * len(header))
    print("\n各通道数下，本机稳定通过的最高每通道采样率:")
    for nch in nsets:
        ok = [r for r in rows if r["nchan"] == nch and r["ok"]]
        if ok:
            best = max(ok, key=lambda x: x["actual_set"] or 0)
            print(
                f"  {nch} 通道: {fmt_rate(best['actual_set'])} "
                f"(合计约 {best['agg_MBps_sc16']:.0f} MB/s sc16)"
            )
        else:
            any_dev = [r for r in rows if r["nchan"] == nch and r["device_ok"]]
            if any_dev:
                print(f"  {nch} 通道: 无稳定档（设备可设，但主机收不过来）")
            else:
                print(f"  {nch} 通道: 无可用结果")

    n_ok = sum(1 for r in rows if r["ok"])
    return 0 if n_ok else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\n用户中断")
        raise SystemExit(130)
