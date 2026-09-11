#include "x410_device_service.h"

/** Offline / Windows Spectrum build: no libuhd. Hardware tabs stay visible but inactive. */

QString X410DeviceService::defaultDevArgs()
{
    return QStringLiteral("type=x4xx,mgmt_addr=192.168.50.2,addr=192.168.10.2");
}

QString X410DeviceService::devArgValue(const QString &devArgs, const QString &key, const QString &fallback)
{
    Q_UNUSED(devArgs);
    Q_UNUSED(key);
    return fallback;
}

QStringList X410DeviceService::parseDevArgsKeys(const QString &devArgs)
{
    Q_UNUSED(devArgs);
    return {};
}

QList<X410ChannelTarget> X410DeviceService::channelTargets(const QString &devArgs)
{
    Q_UNUSED(devArgs);
    return {};
}

QString X410DeviceService::hostIpOnSubnet(const QString &peerIp)
{
    Q_UNUSED(peerIp);
    return {};
}

X410PingResult X410DeviceService::pingOne(const X410ChannelTarget &target)
{
    X410PingResult r;
    r.name = target.name;
    r.peerIp = target.peerIp;
    r.ok = false;
    r.summary = QStringLiteral("offline build — ping disabled");
    return r;
}

QString X410DeviceService::formatDeviceAddrs(const QString &devArgs)
{
    Q_UNUSED(devArgs);
    return QStringLiteral("UHD disabled (X410_OFFLINE_SPECTRUM). Use Spectrum → IQ file.");
}

static X410DeviceServiceResult offlineResult(const QString &action)
{
    X410DeviceServiceResult r;
    r.ok = false;
    r.text = QStringLiteral("[%1] Hardware / UHD not available in Windows offline Spectrum build.\n"
                            "Use Spectrum tab → IQ file → Enable detection → Start waterfall.")
                 .arg(action);
    return r;
}

X410DeviceServiceResult X410DeviceService::showHostIps(const QString &devArgs)
{
    Q_UNUSED(devArgs);
    return offlineResult(QStringLiteral("Show IPs"));
}

X410DeviceServiceResult X410DeviceService::pingPeers(const QString &devArgs)
{
    Q_UNUSED(devArgs);
    return offlineResult(QStringLiteral("Ping"));
}

X410DeviceServiceResult X410DeviceService::findDevices(const QString &devArgs)
{
    Q_UNUSED(devArgs);
    return offlineResult(QStringLiteral("Find"));
}

X410DeviceServiceResult X410DeviceService::probeDevice(const QString &devArgs)
{
    Q_UNUSED(devArgs);
    return offlineResult(QStringLiteral("Probe"));
}

X410DeviceServiceResult X410DeviceService::checkNetwork(const QString &devArgs)
{
    Q_UNUSED(devArgs);
    return offlineResult(QStringLiteral("Check network"));
}

X410DeviceServiceResult X410DeviceService::verifyRx(const QString &devArgs, double fcHz, double gainDb, double fsHz)
{
    Q_UNUSED(devArgs);
    Q_UNUSED(fcHz);
    Q_UNUSED(gainDb);
    Q_UNUSED(fsHz);
    return offlineResult(QStringLiteral("Verify RX"));
}

X410DeviceServiceResult X410DeviceService::measureRxRate(const QString &devArgs, double fcHz, double gainDb,
                                                        double fsHz, double durationSec, bool probeOnly)
{
    Q_UNUSED(devArgs);
    Q_UNUSED(fcHz);
    Q_UNUSED(gainDb);
    Q_UNUSED(fsHz);
    Q_UNUSED(durationSec);
    Q_UNUSED(probeOnly);
    return offlineResult(QStringLiteral("RX rate"));
}
