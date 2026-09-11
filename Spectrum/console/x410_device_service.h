#ifndef X410_DEVICE_SERVICE_H
#define X410_DEVICE_SERVICE_H

#include <QString>
#include <QStringList>

struct X410ChannelTarget {
    QString name;
    QString peerIp;
    QString recommendedHostIp;
};

struct X410PingResult {
    QString name;
    QString peerIp;
    QString hostIp;
    bool ok = false;
    QString summary;
};

struct X410DeviceServiceResult {
    bool ok = false;
    QString text;
    /** Device max RX rate from master clock / UHD (Hz); syncs Live fs. */
    double measuredMaxFsHz = 0.0;

    QString fpgaImage;
    double masterClockHz = 0.0;
    double deviceMaxFsHz = 0.0;
    double testActualFsHz = 0.0;
    double hostSustainedMsps = 0.0;
    qulonglong rxSamples = 0;
    double rxPowerDb = 0.0;
    bool rxPass = false;
};

class X410DeviceService {
public:
    static QString defaultDevArgs();

    static X410DeviceServiceResult showHostIps(const QString &devArgs);
    static X410DeviceServiceResult pingPeers(const QString &devArgs);
    static X410DeviceServiceResult findDevices(const QString &devArgs);
    static X410DeviceServiceResult probeDevice(const QString &devArgs);
    static X410DeviceServiceResult checkNetwork(const QString &devArgs);
    static X410DeviceServiceResult verifyRx(const QString &devArgs, double fcHz, double gainDb, double fsHz);
    static X410DeviceServiceResult measureRxRate(const QString &devArgs, double fcHz, double gainDb, double fsHz,
                                                 double durationSec, bool probeOnly = false);

    static QStringList parseDevArgsKeys(const QString &devArgs);
    static QString devArgValue(const QString &devArgs, const QString &key, const QString &fallback = QString());

private:
    static QList<X410ChannelTarget> channelTargets(const QString &devArgs);
    static QString hostIpOnSubnet(const QString &peerIp);
    static X410PingResult pingOne(const X410ChannelTarget &target);
    static QString formatDeviceAddrs(const QString &devArgs);
};

#endif
