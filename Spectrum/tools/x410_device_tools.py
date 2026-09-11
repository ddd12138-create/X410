#!/usr/bin/env python3
"""USRP X410 device discovery, connectivity, and quick RX checks."""

import argparse
import json
import subprocess
import sys
import time

DEFAULT_DEV_ARGS = (
    "type=x4xx,"
    "addr=192.168.10.2,second_addr=192.168.11.2,"
    "third_addr=192.168.12.2,fourth_addr=192.168.13.2"
)

# Windows / Ettus typical point-to-point data plane (host .1, X410 .2)
HOST_RECOMMENDED = {
    "ch0": "192.168.10.1",
    "ch1": "192.168.11.1",
    "ch2": "192.168.12.1",
    "ch3": "192.168.13.1",
}

X410_IPS = {
    "mgmt": "192.168.50.2",
    "ch0": "192.168.10.2",
    "ch1": "192.168.11.2",
    "ch2": "192.168.12.2",
    "ch3": "192.168.13.2",
}

PEER_TO_HOST_KEY = {
    "192.168.10.2": "ch0",
    "192.168.11.2": "ch1",
    "192.168.12.2": "ch2",
    "192.168.13.2": "ch3",
}


def emit(tag, msg=""):
    sys.stdout.write("%s:%s\n" % (tag, msg))
    sys.stdout.flush()


def parse_dev_args(dev_args):
    out = {}
    for part in dev_args.split(","):
        part = part.strip()
        if not part or "=" not in part:
            continue
        key, val = part.split("=", 1)
        out[key.strip()] = val.strip()
    return out


def build_dev_args(mgmt, ch0, ch1, ch2, ch3, dev_type="x4xx"):
    if mgmt and mgmt.lower() not in ("", "none", "off", "0"):
        return (
            "type=%s,mgmt_addr=%s,addr=%s,second_addr=%s,third_addr=%s,fourth_addr=%s"
            % (dev_type, mgmt, ch0, ch1, ch2, ch3)
        )
    return (
        "type=%s,addr=%s,second_addr=%s,third_addr=%s,fourth_addr=%s"
        % (dev_type, ch0, ch1, ch2, ch3)
    )


def host_ip_on_subnet(host_ips, peer_ip):
    parts = peer_ip.split(".")
    if len(parts) != 4:
        return None
    prefix = ".".join(parts[:3]) + "."
    for hip in host_ips:
        if hip.startswith(prefix):
            return hip
    return None


def read_arp(peer_ip):
    try:
        out = subprocess.check_output(["arp", "-n", peer_ip], universal_newlines=True, stderr=subprocess.DEVNULL)
        return out.strip()
    except (subprocess.SubprocessError, FileNotFoundError):
        return ""


def collect_host_ips():
    ips = []
    try:
        out = subprocess.check_output(["ip", "-4", "addr", "show"], universal_newlines=True, timeout=5)
    except (subprocess.SubprocessError, FileNotFoundError):
        return ips
    for line in out.splitlines():
        line = line.strip()
        if line.startswith("inet "):
            ip = line.split()[1].split("/")[0]
            ips.append(ip)
    return ips


def ping_host(ip, count=2, timeout_s=1.0, source_ip=None):
    try:
        cmd = ["ping", "-c", str(count), "-W", str(max(1, int(timeout_s)))]
        if source_ip:
            cmd.extend(["-I", source_ip])
        cmd.append(ip)
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
            timeout=max(3, count * timeout_s + 2),
        )
        ok = proc.returncode == 0
        summary = ""
        for line in proc.stdout.splitlines():
            if "packet loss" in line or "statistics" in line:
                summary = line.strip()
        return ok, summary or proc.stdout.strip().splitlines()[-1] if proc.stdout else "no output"
    except subprocess.TimeoutExpired:
        return False, "timeout"
    except FileNotFoundError:
        return False, "ping not installed"


def run_uhd_find(dev_args):
    variants = [dev_args]
    parsed = parse_dev_args(dev_args)
    if "mgmt_addr" in parsed:
        no_mgmt = ",".join("%s=%s" % (k, v) for k, v in parsed.items() if k != "mgmt_addr")
        variants.append("type=%s,addr=%s" % (parsed.get("type", "x4xx"), parsed.get("addr", "192.168.10.2")))
        variants.append(no_mgmt)
    seen = set()
    chunks = []
    found = False
    for args in variants:
        if args in seen:
            continue
        seen.add(args)
        try:
            proc = subprocess.run(
                ["uhd_find_devices", "--args=%s" % args],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                universal_newlines=True,
                timeout=15,
            )
            text = proc.stdout.strip()
            chunks.append("args=%s\n%s" % (args, text))
            if "addr" in text.lower() and "no uhd devices found" not in text.lower():
                found = True
        except subprocess.TimeoutExpired:
            chunks.append("args=%s\n(timeout)" % args)
        except FileNotFoundError:
            return False, "uhd_find_devices not found (install uhd-host)"
    return found, "\n\n".join(chunks)


def run_uhd_probe(dev_args):
    try:
        proc = subprocess.run(
            ["uhd_usrp_probe", "--args=%s" % dev_args],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
            timeout=30,
        )
        text = proc.stdout.strip()
        if proc.returncode != 0 and not text:
            text = "probe failed (code %d)" % proc.returncode
        ok = proc.returncode == 0 and "error" not in text.lower()[:120]
        return ok, text
    except subprocess.TimeoutExpired:
        return False, "uhd_usrp_probe timeout"
    except FileNotFoundError:
        return False, "uhd_usrp_probe not found (install uhd-host)"


def cmd_show_ips(_args):
    host_ips = collect_host_ips()
    emit("RESULT", json.dumps({"host_ips": host_ips, "x410_defaults": X410_IPS, "host_recommended": HOST_RECOMMENDED}))
    lines = [
        "X410 data plane (match Windows static IP layout):",
        "  Channel   Host (recommended)   X410 (device)",
        "  CH0       192.168.10.1         192.168.10.2",
        "  CH1       192.168.11.1         192.168.11.2",
        "  CH2       192.168.12.1         192.168.12.2",
        "  CH3       192.168.13.1         192.168.13.2",
        "",
        "Host IPv4 addresses on this machine:",
    ]
    for ip in host_ips:
        lines.append("  %s" % ip)
    lines.append("")
    lines.append("Recommended dev_args (data-only):")
    lines.append("  %s" % DEFAULT_DEV_ARGS)

    hints = []
    for key, want in HOST_RECOMMENDED.items():
        peer = X410_IPS[key]
        have = host_ip_on_subnet(host_ips, peer)
        if have is None:
            hints.append("Missing host IP on %s.0/24 — run: sudo bash x410_console/scripts/setup_x410_network.sh" % peer.rsplit(".", 1)[0])
        elif have != want:
            hints.append("%s host is %s (recommended %s) — OK if /24 route exists, prefer .1 like Windows" % (key, have, want))

    if "mgmt_addr" not in parse_dev_args(getattr(_args, "dev_args", DEFAULT_DEV_ARGS)):
        hints.append("Using data-only dev_args (no mgmt_addr) — fine when only 4 data ports are cabled.")

    if not any(ip.startswith("192.168.50.") for ip in host_ips):
        hints.append("No 192.168.50.x host IP — mgmt port optional if data-plane discovery works.")

    # VMware / single-NIC note
    x410_subnets = [ip for ip in host_ips if ip.startswith(("192.168.10.", "192.168.11.", "192.168.12.", "192.168.13."))]
    if len(x410_subnets) >= 4:
        hints.append(
            "All 4 subnets on one Linux iface is OK for lab; on VMware bridge each Windows "
            "Ethernet (3/4/5/6) to a separate VM vNIC for best match."
        )

    if hints:
        lines.append("")
        lines.append("Hints:")
        for h in hints:
            lines.append("  - " + h)
    emit("TEXT", "\n".join(lines))
    return 0


def cmd_check_network(args):
    host_ips = collect_host_ips()
    parsed = parse_dev_args(args.dev_args)
    lines = ["Network check for X410", "dev_args: %s" % args.dev_args, ""]
    results = {"channels": {}, "arp": {}, "uhd_find": False}

    channel_map = [
        ("ch0", parsed.get("addr", X410_IPS["ch0"])),
        ("ch1", parsed.get("second_addr", X410_IPS["ch1"])),
        ("ch2", parsed.get("third_addr", X410_IPS["ch2"])),
        ("ch3", parsed.get("fourth_addr", X410_IPS["ch3"])),
    ]
    any_ok = False
    for name, peer in channel_map:
        src = host_ip_on_subnet(host_ips, peer)
        want = HOST_RECOMMENDED.get(name, "")
        ok, summary = ping_host(peer, count=2, source_ip=src)
        arp_line = read_arp(peer)
        arp_bad = "incomplete" in arp_line.lower() or not arp_line
        if ok:
            any_ok = True
        lines.append("[%s] peer %s  host %s (want %s)  ping=%s  arp=%s" % (
            "OK" if ok else "FAIL", peer, src or "MISSING", want,
            "OK" if ok else summary, arp_line or "no entry"))
        results["channels"][name] = {"peer": peer, "host": src, "ping_ok": ok, "arp": arp_line}
        results["arp"][peer] = arp_line

    if "mgmt_addr" in parsed:
        mgmt = parsed["mgmt_addr"]
        ok, summary = ping_host(mgmt, count=2)
        lines.append("[mgmt] %s ping=%s (%s)" % (mgmt, "OK" if ok else "FAIL", summary))
        if ok:
            any_ok = True

    lines.append("")
    ok_find, find_text = run_uhd_find(args.dev_args)
    results["uhd_find"] = ok_find
    lines.append("UHD find: %s" % ("FOUND" if ok_find else "NOT FOUND"))
    if not ok_find:
        lines.append(find_text.split("\n")[0] if find_text else "")

    if not any_ok:
        lines.extend([
            "",
            "Troubleshooting:",
            "  1. sudo bash x410_console/scripts/setup_x410_network.sh",
            "  2. VMware: set 4 adapters to Bridged -> matching Windows Ethernet 3/4/5/6",
            "  3. Confirm X410 powered and links up (Windows can ping .2 first)",
            "  4. Retry: x410_device_tools.py find --dev-args \"<data-only dev_args>\"",
        ])

    emit("RESULT", json.dumps(results))
    emit("TEXT", "\n".join(lines))
    return 0 if any_ok and ok_find else 1


def cmd_ping(args):
    parsed = parse_dev_args(args.dev_args)
    host_ips = collect_host_ips()
    targets = [
        ("ch0", parsed.get("addr", X410_IPS["ch0"])),
        ("ch1", parsed.get("second_addr", X410_IPS["ch1"])),
        ("ch2", parsed.get("third_addr", X410_IPS["ch2"])),
        ("ch3", parsed.get("fourth_addr", X410_IPS["ch3"])),
    ]
    if "mgmt_addr" in parsed:
        targets.insert(0, ("mgmt", parsed["mgmt_addr"]))
    lines = ["Ping results (dev_args=%s):" % args.dev_args]
    results = {}
    for name, ip in targets:
        src = host_ip_on_subnet(host_ips, ip) if name != "mgmt" else None
        ok, summary = ping_host(ip, count=args.count, source_ip=src)
        results[name] = {"ip": ip, "host": src, "ok": ok, "summary": summary}
        status = "OK" if ok else "FAIL"
        src_note = (" via %s" % src) if src else ""
        lines.append("  [%s] %s (%s)%s — %s" % (status, name, ip, src_note, summary))
    emit("RESULT", json.dumps(results))
    emit("TEXT", "\n".join(lines))
    return 0 if any(v["ok"] for v in results.values()) else 1


def cmd_find(args):
    ok, text = run_uhd_find(args.dev_args)
    emit("TEXT", text)
    emit("RESULT", json.dumps({"found": ok}))
    return 0 if ok else 1


def cmd_probe(args):
    ok, text = run_uhd_probe(args.dev_args)
    emit("TEXT", text)
    emit("RESULT", json.dumps({"ok": ok}))
    return 0 if ok else 1


def _fpga_image_from_find(dev_args):
    try:
        import uhd
        addrs = uhd.find(uhd.device_addr(dev_args))
        if addrs:
            d = addrs[0].to_dict()
            return d.get("fpga", "unknown")
    except Exception:
        pass
    return "unknown"


def _probe_device_max_rx_rate(usrp, dev_args):
    fpga = _fpga_image_from_find(dev_args)
    mcr = float(usrp.get_master_clock_rate())
    rx_rates = usrp.get_rx_rates(0)
    candidates = []
    seen = set()
    for hz in [mcr, 250e6, 245.76e6, float(rx_rates.stop())]:
        key = int(round(hz))
        if key not in seen and hz > 0:
            seen.add(key)
            candidates.append(hz)
    best_actual = 0.0
    best_request = 0.0
    for req in candidates:
        usrp.set_rx_rate(req)
        actual = float(usrp.get_rx_rate())
        if actual > best_actual:
            best_actual = actual
            best_request = req
    lines = [
        "  FPGA image: %s" % fpga,
        "  master clock (internal): %.3f MHz" % (mcr / 1e6),
        "  RX rate range (UHD): %s" % rx_rates.to_pp_string(),
        "  device max RX rate: %.3f Msps (request %.3f Msps -> actual %.3f Msps)" % (
            best_actual / 1e6, best_request / 1e6, best_actual / 1e6),
    ]
    if "200" in fpga or fpga.startswith("X4_") or fpga.startswith("UC_"):
        lines.append("  X4_200 note: max fs ~ master clock (~245.76 / 250 MHz)")
    return fpga, mcr, best_actual, lines


def cmd_verify(args):
    try:
        import numpy as np
        import uhd
    except ImportError as exc:
        emit("TEXT", "Python UHD bindings missing: %s\nUse system python3 (python3-uhd package)." % exc)
        emit("RESULT", json.dumps({"ok": False, "error": str(exc)}))
        return 1

    lines = ["Clock / sample rate probe", "dev_args: %s" % args.dev_args]
    try:
        usrp = uhd.usrp.MultiUSRP(args.dev_args)
    except RuntimeError as exc:
        emit("TEXT", "MultiUSRP failed: %s" % exc)
        emit("RESULT", json.dumps({"ok": False, "error": str(exc)}))
        return 1

    fpga, mcr, device_max_fs, probe_lines = _probe_device_max_rx_rate(usrp, args.dev_args)
    lines.extend(probe_lines)

    lines.append("")
    lines.append("Quick RX test")
    usrp.set_rx_rate(args.fs)
    actual_fs = float(usrp.get_rx_rate())
    lines.append("  requested test fs: %.3f Msps" % (args.fs / 1e6))
    lines.append("  actual test fs: %.3f Msps" % (actual_fs / 1e6))

    usrp.set_rx_freq(uhd.libpyuhd.types.tune_request(args.fc))
    usrp.set_rx_gain(args.gain)
    st = uhd.usrp.StreamArgs("fc32", "sc16")
    streamer = usrp.get_rx_stream(st)
    md = uhd.types.RXMetadata()
    buf = np.zeros(args.num_samps, dtype=np.complex64)
    cmd = uhd.types.StreamCMD(uhd.types.StreamMode.num_done)
    cmd.num_samps = args.num_samps
    cmd.stream_now = True
    streamer.issue_stream_cmd(cmd)
    n = streamer.recv(buf, md, timeout=5.0)
    power = float(np.mean(np.abs(buf[:n]) ** 2)) if n > 0 else 0.0
    power_db = 10.0 * __import__("math").log10(power + 1e-20)

    info = {
        "ok": n > 0 and md.error_code == uhd.types.RXMetadataErrorCode.none and device_max_fs > 0,
        "samples": int(n),
        "power_db": round(power_db, 2),
        "requested_fs": args.fs,
        "actual_fs": actual_fs,
        "device_max_fs_hz": device_max_fs,
        "master_clock_hz": mcr,
        "fpga": fpga,
        "fc": args.fc,
        "gain": args.gain,
        "mboard": usrp.get_mboard_name(),
        "serial": usrp.get_usrp_rx_info(0).get("serial", "?"),
    }
    lines.append("  board: %s" % info["mboard"])
    lines.append("  serial: %s" % info["serial"])
    lines.append("  samples: %d" % info["samples"])
    lines.append("  mean power: %.2f dB" % info["power_db"])
    lines.append("  RX metadata: %s" % md.strerror())
    emit("TEXT", "\n".join(lines))
    emit("RESULT", json.dumps(info))
    return 0 if info["ok"] else 1


def cmd_rx_rate(args):
    try:
        import numpy as np
        import uhd
    except ImportError as exc:
        emit("TEXT", "Python UHD bindings missing: %s" % exc)
        return 1

    duration = max(0.5, args.duration)
    chunk = max(4096, args.chunk)
    probe_only = getattr(args, "probe_only", False)
    lines = ["Clock / max RX rate probe (X4_200)" if probe_only
             else "Max RX rate + host throughput check"]
    try:
        usrp = uhd.usrp.MultiUSRP(args.dev_args)
    except RuntimeError as exc:
        emit("TEXT", "MultiUSRP failed: %s" % exc)
        return 1

    fpga, mcr, device_max_fs, probe_lines = _probe_device_max_rx_rate(usrp, args.dev_args)
    lines.extend(probe_lines)

    if probe_only:
        info = {"ok": device_max_fs > 0, "measured_max_fs_hz": device_max_fs, "master_clock_hz": mcr, "fpga": fpga}
        lines.append("")
        lines.append("  recommended Live fs: %.0f Hz" % device_max_fs)
        emit("TEXT", "\n".join(lines))
        emit("RESULT", json.dumps(info))
        return 0 if info["ok"] else 1

    usrp.set_rx_freq(uhd.libpyuhd.types.tune_request(args.fc))
    usrp.set_rx_gain(args.gain)
    st = uhd.usrp.StreamArgs("fc32", "sc16")
    streamer = usrp.get_rx_stream(st)
    md = uhd.types.RXMetadata()
    buf = np.zeros(chunk, dtype=np.complex64)
    usrp.set_rx_rate(device_max_fs)
    try:
        streamer.issue_stream_cmd(uhd.types.StreamCMD(uhd.types.StreamMode.stop_cont))
    except Exception:
        pass
    time.sleep(0.1)
    cmd = uhd.types.StreamCMD(uhd.types.StreamMode.start_cont)
    cmd.stream_now = True
    streamer.issue_stream_cmd(cmd)
    t0 = time.monotonic()
    while time.monotonic() - t0 < 0.5:
        streamer.recv(buf, md, timeout=1.0)
    total = 0
    t0 = time.monotonic()
    while time.monotonic() - t0 < duration:
        n = streamer.recv(buf, md, timeout=1.0)
        if n > 0:
            total += n
    elapsed = max(1e-6, time.monotonic() - t0)
    host_msps = total / elapsed / 1e6
    try:
        streamer.issue_stream_cmd(uhd.types.StreamCMD(uhd.types.StreamMode.stop_cont))
    except Exception:
        pass

    device_msps = device_max_fs / 1e6
    host_eff = host_msps / device_msps if device_msps > 0 else 0.0
    lines.append("")
    lines.append("Host throughput (informational, not device max fs)")
    lines.append("  at device max %.3f Msps for %.1f s" % (device_msps, duration))
    lines.append("  host sustained: %.2f Msps (%.1f%% of device rate)" % (host_msps, host_eff * 100.0))
    if host_eff < 0.75:
        lines.append("  note: host/network may limit streaming; Live fs still uses device max above")
    lines.append("")
    lines.append("  recommended Live fs: %.0f Hz" % device_max_fs)

    info = {
        "ok": device_max_fs > 0,
        "measured_max_fs_hz": device_max_fs,
        "host_sustained_msps": round(host_msps, 2),
        "master_clock_hz": mcr,
        "fpga": fpga,
    }
    emit("TEXT", "\n".join(lines))
    emit("RESULT", json.dumps(info))
    return 0 if info["ok"] else 1


def main():
    p = argparse.ArgumentParser(description="X410 device tools")
    p.add_argument("--dev-args", default=DEFAULT_DEV_ARGS)
    sub = p.add_subparsers(dest="cmd")

    sub.add_parser("show-ips")
    sub.add_parser("check-network")
    ping_p = sub.add_parser("ping")
    ping_p.add_argument("--count", type=int, default=2)
    sub.add_parser("find")
    sub.add_parser("probe")

    verify_p = sub.add_parser("verify")
    verify_p.add_argument("--fc", type=float, default=2.44e9)
    verify_p.add_argument("--gain", type=float, default=30.0)
    verify_p.add_argument("--fs", type=float, default=100e6)
    verify_p.add_argument("--num-samps", type=int, default=100000)

    rate_p = sub.add_parser("rx-rate")
    rate_p.add_argument("--fc", type=float, default=2.44e9)
    rate_p.add_argument("--gain", type=float, default=30.0)
    rate_p.add_argument("--fs", type=float, default=100e6)
    rate_p.add_argument("--duration", type=float, default=2.0)
    rate_p.add_argument("--chunk", type=int, default=65536)
    rate_p.add_argument("--probe-only", action="store_true")

    args = p.parse_args()
    if not args.cmd:
        p.print_help()
        return 1
    handlers = {
        "show-ips": cmd_show_ips,
        "check-network": cmd_check_network,
        "ping": cmd_ping,
        "find": cmd_find,
        "probe": cmd_probe,
        "verify": cmd_verify,
        "rx-rate": cmd_rx_rate,
    }
    return handlers[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
