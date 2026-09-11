#include "x410_device_service.h"

#include <QHostAddress>
#include <QNetworkInterface>
#include <QProcess>
#include <QRegExp>

#include <uhd/device.hpp>
#include <uhd/exception.hpp>
#include <uhd/types/tune_request.hpp>
#include <uhd/usrp/multi_usrp.hpp>
#include <cmath>
#include <chrono>
#include <complex>
#include <thread>
#include <vector>
#include <algorithm>
#include <set>

namespace {

QStringList hostIpv4Addresses()
{
    QStringList ips;
    const QList<QHostAddress> addrs = QNetworkInterface::allAddresses();
    for (const QHostAddress &addr : addrs) {
        if (addr.protocol() == QAbstractSocket::IPv4Protocol)
            ips << addr.toString();
    }
    return ips;
}

std::string toStd(const QString &s)
{
    return s.toStdString();
}

QString fpgaImageFromFind(const QString &devArgs)
{
    try {
        const uhd::device_addrs_t addrs = uhd::device::find(uhd::device_addr_t(toStd(devArgs)));
        if (!addrs.empty() && addrs.front().has_key("fpga"))
            return QString::fromStdString(addrs.front().get("fpga"));
    } catch (...) {
    }
    return QStringLiteral("unknown");
}

bool is200MHzFpgaImage(const QString &fpga)
{
    return fpga.contains(QStringLiteral("200"), Qt::CaseInsensitive)
           || fpga.startsWith(QStringLiteral("X4_"), Qt::CaseInsensitive)
           || fpga.startsWith(QStringLiteral("UC_"), Qt::CaseInsensitive);
}

struct DeviceRateProbe {
    QString fpgaImage;
    double masterClockHz = 0.0;
    double deviceMaxFsHz = 0.0;
    QStringList lines;
};

DeviceRateProbe probeDeviceMaxRxRate(const uhd::usrp::multi_usrp::sptr &usrp, const QString &devArgs)
{
    DeviceRateProbe probe;
    probe.fpgaImage = fpgaImageFromFind(devArgs);
    probe.masterClockHz = usrp->get_master_clock_rate();
    const uhd::meta_range_t rxRates = usrp->get_rx_rates(0);

    std::set<long long> candidateKeys;
    std::vector<double> candidates;
    auto addCandidate = [&](double hz) {
        if (hz <= 0.0)
            return;
        const long long key = static_cast<long long>(std::llround(hz));
        if (candidateKeys.insert(key).second)
            candidates.push_back(hz);
    };

    addCandidate(probe.masterClockHz);
    addCandidate(250e6);
    addCandidate(245.76e6);
    addCandidate(rxRates.stop());
    for (const uhd::range_t &range : rxRates) {
        addCandidate(range.start());
        addCandidate(range.stop());
    }

    double bestActual = 0.0;
    double bestRequest = 0.0;
    for (const double requested : candidates) {
        usrp->set_rx_rate(requested);
        const double actual = usrp->get_rx_rate();
        if (actual > bestActual) {
            bestActual = actual;
            bestRequest = requested;
        }
    }

    probe.deviceMaxFsHz = bestActual;
    probe.lines << QString("  FPGA image: %1").arg(probe.fpgaImage);
    probe.lines << QString("  master clock (internal): %1 MHz").arg(probe.masterClockHz / 1e6, 0, 'f', 3);
    probe.lines << QString("  RX rate range (UHD): %1")
                       .arg(QString::fromStdString(rxRates.to_pp_string()));
    probe.lines << QString("  device max RX rate: %1 Msps (request %2 Msps → actual %3 Msps)")
                       .arg(bestActual / 1e6, 0, 'f', 3)
                       .arg(bestRequest / 1e6, 0, 'f', 3)
                       .arg(bestActual / 1e6, 0, 'f', 3);

    if (is200MHzFpgaImage(probe.fpgaImage)) {
        probe.lines << QString("  X4_200 note: max fs ≈ master clock (~245.76 / 250 MHz)");
        if (bestActual < 200e6) {
            probe.lines << QString("  warning: measured device max %1 Msps is below X4_200 expectation (~250 Msps)")
                               .arg(bestActual / 1e6, 0, 'f', 2);
        }
    }

    return probe;
}

void recvForDuration(uhd::rx_streamer::sptr stream, std::vector<std::complex<float>> &buff, double durationSec)
{
    if (durationSec <= 0.0)
        return;
    uhd::rx_metadata_t md;
    const size_t chunk = buff.size();
    uhd::stream_cmd_t startCmd(uhd::stream_cmd_t::STREAM_MODE_START_CONTINUOUS);
    startCmd.stream_now = true;
    stream->issue_stream_cmd(startCmd);

    const auto t0 = std::chrono::steady_clock::now();
    const auto limit = t0 + std::chrono::milliseconds(static_cast<int>(durationSec * 1000));
    while (std::chrono::steady_clock::now() < limit) {
        const size_t n = stream->recv(buff.data(), chunk, md, 1.0);
        if (n == 0)
            continue;
        if (md.error_code != uhd::rx_metadata_t::ERROR_CODE_NONE)
            break;
    }
    stream->issue_stream_cmd(uhd::stream_cmd_t(uhd::stream_cmd_t::STREAM_MODE_STOP_CONTINUOUS));
}

double measureHostSustainedMsps(const uhd::usrp::multi_usrp::sptr &usrp, uhd::rx_streamer::sptr stream,
                                std::vector<std::complex<float>> &buff, double deviceFsHz, double measureSec)
{
    usrp->set_rx_rate(deviceFsHz);
    const double actual = usrp->get_rx_rate();

    stream->issue_stream_cmd(uhd::stream_cmd_t(uhd::stream_cmd_t::STREAM_MODE_STOP_CONTINUOUS));
    std::this_thread::sleep_for(std::chrono::milliseconds(100));

    recvForDuration(stream, buff, 0.5);

    uhd::rx_metadata_t md;
    const size_t chunk = buff.size();
    size_t total = 0;
    const auto t0 = std::chrono::steady_clock::now();
    const auto limit = t0 + std::chrono::milliseconds(static_cast<int>(measureSec * 1000));
    while (std::chrono::steady_clock::now() < limit) {
        const size_t n = stream->recv(buff.data(), chunk, md, 1.0);
        if (n > 0)
            total += n;
        if (md.error_code != uhd::rx_metadata_t::ERROR_CODE_NONE)
            break;
    }
    stream->issue_stream_cmd(uhd::stream_cmd_t(uhd::stream_cmd_t::STREAM_MODE_STOP_CONTINUOUS));

    const double elapsed =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    Q_UNUSED(actual);
    return total / std::max(elapsed, 1e-6) / 1e6;
}

} // namespace

QString X410DeviceService::defaultDevArgs()
{
    return QStringLiteral("type=x4xx,addr=192.168.10.2,second_addr=192.168.11.2,"
                          "third_addr=192.168.12.2,fourth_addr=192.168.13.2");
}

QString X410DeviceService::devArgValue(const QString &devArgs, const QString &key, const QString &fallback)
{
    const QRegExp re(key + QStringLiteral("=([^,]+)"));
    return re.indexIn(devArgs) >= 0 ? re.cap(1).trimmed() : fallback;
}

QList<X410ChannelTarget> X410DeviceService::channelTargets(const QString &devArgs)
{
    QList<X410ChannelTarget> out;
    out.append({"CH0", devArgValue(devArgs, "addr", "192.168.10.2"), "192.168.10.1"});
    out.append({"CH1", devArgValue(devArgs, "second_addr", "192.168.11.2"), "192.168.11.1"});
    out.append({"CH2", devArgValue(devArgs, "third_addr", "192.168.12.2"), "192.168.12.1"});
    out.append({"CH3", devArgValue(devArgs, "fourth_addr", "192.168.13.2"), "192.168.13.1"});
    return out;
}

QString X410DeviceService::hostIpOnSubnet(const QString &peerIp)
{
    const QStringList parts = peerIp.split('.');
    if (parts.size() != 4)
        return QString();
    const QString prefix = parts.at(0) + '.' + parts.at(1) + '.' + parts.at(2) + '.';
    for (const QString &ip : hostIpv4Addresses()) {
        if (ip.startsWith(prefix))
            return ip;
    }
    return QString();
}

X410PingResult X410DeviceService::pingOne(const X410ChannelTarget &target)
{
    X410PingResult r;
    r.name = target.name;
    r.peerIp = target.peerIp;
    r.hostIp = hostIpOnSubnet(target.peerIp);

    QStringList args;
    args << "-c" << "2" << "-W" << "2";
    if (!r.hostIp.isEmpty())
        args << "-I" << r.hostIp;
    args << target.peerIp;

    QProcess proc;
    proc.start("ping", args);
    if (!proc.waitForFinished(8000)) {
        proc.kill();
        r.summary = "timeout";
        return r;
    }

    const QString out = QString::fromUtf8(proc.readAllStandardOutput() + proc.readAllStandardError());
    r.ok = (proc.exitCode() == 0);
    for (const QString &line : out.split('\n')) {
        if (line.contains("packet loss") || line.contains("packets transmitted")) {
            r.summary = line.trimmed();
            break;
        }
    }
    if (r.summary.isEmpty())
        r.summary = out.trimmed().split('\n').last();
    return r;
}

QString X410DeviceService::formatDeviceAddrs(const QString &devArgs)
{
    try {
        const uhd::device_addrs_t addrs = uhd::device::find(uhd::device_addr_t(toStd(devArgs)));
        if (addrs.empty())
            return QStringLiteral("No UHD devices found.");

        QStringList lines;
        for (size_t i = 0; i < addrs.size(); ++i) {
            lines << QString("--- Device %1 ---").arg(i);
            const uhd::device_addr_t &addr = addrs.at(i);
            for (const auto &key : addr.keys()) {
                lines << QString("  %1: %2")
                             .arg(QString::fromStdString(key))
                             .arg(QString::fromStdString(addr.get(key)));
            }
        }
        return lines.join('\n');
    } catch (const std::exception &ex) {
        return QString("UHD find error: %1").arg(ex.what());
    }
}

X410DeviceServiceResult X410DeviceService::showHostIps(const QString &devArgs)
{
    X410DeviceServiceResult r;
    QStringList lines;
    lines << "X410 data plane (host .1, device .2):";
    lines << "  CH0  host 192.168.10.1  ->  device 192.168.10.2";
    lines << "  CH1  host 192.168.11.1  ->  device 192.168.11.2";
    lines << "  CH2  host 192.168.12.1  ->  device 192.168.12.2";
    lines << "  CH3  host 192.168.13.1  ->  device 192.168.13.2";
    lines << "";
    lines << "Host IPv4 on this machine:";
    for (const QString &ip : hostIpv4Addresses())
        lines << "  " + ip;
    lines << "";
    lines << "dev_args:";
    lines << "  " + (devArgs.isEmpty() ? defaultDevArgs() : devArgs);

    bool anyHost = false;
    for (const X410ChannelTarget &ch : channelTargets(devArgs)) {
        const QString have = hostIpOnSubnet(ch.peerIp);
        if (!have.isEmpty()) {
            anyHost = true;
            if (have != ch.recommendedHostIp)
                lines << QString("  %1: host %2 (recommended %3)").arg(ch.name, have, ch.recommendedHostIp);
        } else {
            lines << QString("  %1: no host IP on %2.x subnet").arg(ch.name, ch.peerIp.section('.', 0, 2));
        }
    }

    r.text = lines.join('\n');
    r.ok = anyHost;
    return r;
}

X410DeviceServiceResult X410DeviceService::pingPeers(const QString &devArgs)
{
    X410DeviceServiceResult r;
    QStringList lines;
    lines << "Ping (dev_args: " + devArgs + ")";

    bool anyOk = false;
    const QString mgmt = devArgValue(devArgs, "mgmt_addr");
    if (!mgmt.isEmpty()) {
        X410ChannelTarget mgmtTarget{"mgmt", mgmt, QString()};
        const X410PingResult pr = pingOne(mgmtTarget);
        lines << QString("  [%1] mgmt %2 — %3").arg(pr.ok ? "OK" : "FAIL", pr.peerIp, pr.summary);
        anyOk = anyOk || pr.ok;
    }

    for (const X410ChannelTarget &ch : channelTargets(devArgs)) {
        const X410PingResult pr = pingOne(ch);
        const QString via = pr.hostIp.isEmpty() ? QString() : QString(" via %1").arg(pr.hostIp);
        lines << QString("  [%1] %2 %3%4 — %5")
                     .arg(pr.ok ? "OK" : "FAIL")
                     .arg(pr.name)
                     .arg(pr.peerIp)
                     .arg(via)
                     .arg(pr.summary);
        anyOk = anyOk || pr.ok;
    }

    r.text = lines.join('\n');
    r.ok = anyOk;
    return r;
}

X410DeviceServiceResult X410DeviceService::findDevices(const QString &devArgs)
{
    X410DeviceServiceResult r;
    r.text = formatDeviceAddrs(devArgs);
    r.ok = !r.text.startsWith("No UHD") && !r.text.startsWith("UHD find error");
    return r;
}

X410DeviceServiceResult X410DeviceService::probeDevice(const QString &devArgs)
{
    X410DeviceServiceResult r;
    try {
        uhd::usrp::multi_usrp::sptr usrp = uhd::usrp::multi_usrp::make(toStd(devArgs));
        r.text = QString::fromStdString(usrp->get_pp_string());
        r.ok = true;
    } catch (const std::exception &ex) {
        r.text = QString("Probe failed: %1").arg(ex.what());
        r.ok = false;
    }
    return r;
}

X410DeviceServiceResult X410DeviceService::checkNetwork(const QString &devArgs)
{
    const X410DeviceServiceResult ping = pingPeers(devArgs);
    const X410DeviceServiceResult find = findDevices(devArgs);

    X410DeviceServiceResult r;
    QStringList lines;
    lines << "Network check";
    lines << ping.text;
    lines << "";
    lines << "UHD find: " + (find.ok ? QStringLiteral("FOUND") : QStringLiteral("NOT FOUND"));
    lines << find.text;
    r.text = lines.join('\n');
    r.ok = ping.ok && find.ok;
    return r;
}

X410DeviceServiceResult X410DeviceService::verifyRx(const QString &devArgs, double fcHz, double gainDb, double fsHz)
{
    X410DeviceServiceResult r;
    const size_t numSamps = 100000;
    try {
        uhd::usrp::multi_usrp::sptr usrp = uhd::usrp::multi_usrp::make(toStd(devArgs));
        const DeviceRateProbe rateProbe = probeDeviceMaxRxRate(usrp, devArgs);

        r.fpgaImage = rateProbe.fpgaImage;
        r.masterClockHz = rateProbe.masterClockHz;
        r.deviceMaxFsHz = rateProbe.deviceMaxFsHz;
        r.measuredMaxFsHz = rateProbe.deviceMaxFsHz;

        QStringList lines;
        lines << "Clock / sample rate probe";
        lines << rateProbe.lines;

        usrp->set_rx_rate(fsHz);
        const double actualFs = usrp->get_rx_rate();
        r.testActualFsHz = actualFs;
        lines << "";
        lines << "Quick RX test";
        lines << QString("  requested test fs: %1 Msps").arg(fsHz / 1e6, 0, 'f', 3);
        lines << QString("  actual test fs: %1 Msps").arg(actualFs / 1e6, 0, 'f', 3);
        if (std::abs(actualFs - fsHz) / std::max(fsHz, 1.0) > 0.001) {
            lines << "  note: UHD coerced rate to master-clock-derived value";
        }

        usrp->set_rx_freq(uhd::tune_request_t(fcHz));
        usrp->set_rx_gain(gainDb);

        uhd::stream_args_t streamArgs("fc32", "sc16");
        uhd::rx_streamer::sptr stream = usrp->get_rx_stream(streamArgs);
        uhd::rx_metadata_t md;
        std::vector<std::complex<float>> buff(numSamps);

        uhd::stream_cmd_t cmd(uhd::stream_cmd_t::STREAM_MODE_NUM_SAMPS_AND_DONE);
        cmd.num_samps = numSamps;
        cmd.stream_now = true;
        stream->issue_stream_cmd(cmd);

        const size_t n = stream->recv(buff.data(), numSamps, md, 5.0);
        double power = 0.0;
        for (size_t i = 0; i < n; ++i)
            power += std::norm(buff[i]);
        if (n > 0)
            power /= static_cast<double>(n);
        const double powerDb = 10.0 * std::log10(power + 1e-20);

        r.rxSamples = static_cast<qulonglong>(n);
        r.rxPowerDb = powerDb;
        r.rxPass = (n > 0 && md.error_code == uhd::rx_metadata_t::ERROR_CODE_NONE);
        r.ok = r.rxPass && rateProbe.deviceMaxFsHz > 0.0;

        lines << QString("  board: %1").arg(QString::fromStdString(usrp->get_mboard_name()));
        lines << QString("  fc: %1 GHz, gain: %2 dB").arg(fcHz / 1e9, 0, 'f', 3).arg(gainDb, 0, 'f', 1);
        lines << QString("  samples: %1").arg(r.rxSamples);
        lines << QString("  mean power: %1 dBFS").arg(powerDb, 0, 'f', 2);
        lines << QString("  metadata: %1").arg(QString::fromStdString(md.strerror()));
        r.text = lines.join('\n');
    } catch (const std::exception &ex) {
        r.text = QString("Verify failed: %1").arg(ex.what());
        r.ok = false;
    }
    return r;
}

X410DeviceServiceResult X410DeviceService::measureRxRate(const QString &devArgs, double fcHz, double gainDb,
                                                         double fsHz, double durationSec, bool probeOnly)
{
    X410DeviceServiceResult r;
    const size_t chunk = 262144;
    try {
        uhd::usrp::multi_usrp::sptr usrp = uhd::usrp::multi_usrp::make(toStd(devArgs));
        const DeviceRateProbe rateProbe = probeDeviceMaxRxRate(usrp, devArgs);

        r.fpgaImage = rateProbe.fpgaImage;
        r.masterClockHz = rateProbe.masterClockHz;
        r.deviceMaxFsHz = rateProbe.deviceMaxFsHz;
        r.measuredMaxFsHz = rateProbe.deviceMaxFsHz;
        r.ok = rateProbe.deviceMaxFsHz > 0.0;

        QStringList lines;
        lines << (probeOnly ? QStringLiteral("Clock / max RX rate probe (X4_200)")
                            : QStringLiteral("Max RX rate + host throughput check"));
        lines << rateProbe.lines;

        if (probeOnly) {
            lines << "";
            lines << QString("  recommended Live fs: %1 Hz").arg(rateProbe.deviceMaxFsHz, 0, 'f', 0);
            r.text = lines.join('\n');
            return r;
        }

        usrp->set_rx_freq(uhd::tune_request_t(fcHz));
        usrp->set_rx_gain(gainDb);

        uhd::stream_args_t streamArgs("fc32", "sc16");
        uhd::rx_streamer::sptr stream = usrp->get_rx_stream(streamArgs);
        std::vector<std::complex<float>> buff(chunk);

        const double hostMsps =
            measureHostSustainedMsps(usrp, stream, buff, rateProbe.deviceMaxFsHz, std::max(1.0, durationSec));
        r.hostSustainedMsps = hostMsps;
        r.testActualFsHz = usrp->get_rx_rate();

        const double deviceMsps = rateProbe.deviceMaxFsHz / 1e6;
        const double hostEfficiency = (deviceMsps > 0.0) ? (hostMsps / deviceMsps) : 0.0;

        lines << "";
        lines << "Host throughput (informational, not device max fs)";
        lines << QString("  at device max %1 Msps for %2 s").arg(deviceMsps, 0, 'f', 3).arg(durationSec, 0, 'f', 1);
        lines << QString("  host sustained: %1 Msps (%2% of device rate)")
                     .arg(hostMsps, 0, 'f', 2)
                     .arg(hostEfficiency * 100.0, 0, 'f', 1);
        if (hostEfficiency < 0.75) {
            lines << "  note: host/network may limit streaming; Live fs still uses device max above";
        }
        if (fsHz > 0.0) {
            lines << QString("  UI test fs request %1 Msps was not used for max measurement")
                         .arg(fsHz / 1e6, 0, 'f', 2);
        }
        lines << "";
        lines << QString("  recommended Live fs: %1 Hz").arg(rateProbe.deviceMaxFsHz, 0, 'f', 0);

        r.text = lines.join('\n');
    } catch (const std::exception &ex) {
        r.text = QString("RX rate test failed: %1").arg(ex.what());
        r.ok = false;
    }
    return r;
}
