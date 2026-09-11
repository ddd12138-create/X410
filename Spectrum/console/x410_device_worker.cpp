#include "x410_device_worker.h"

X410DeviceWorker::X410DeviceWorker(QObject *parent) : QObject(parent) {}

void X410DeviceWorker::runShowIps(const QString &devArgs)
{
    emit finished(QStringLiteral("show-ips"), X410DeviceService::showHostIps(devArgs));
}

void X410DeviceWorker::runPing(const QString &devArgs)
{
    emit finished(QStringLiteral("ping"), X410DeviceService::pingPeers(devArgs));
}

void X410DeviceWorker::runFind(const QString &devArgs)
{
    emit finished(QStringLiteral("find"), X410DeviceService::findDevices(devArgs));
}

void X410DeviceWorker::runProbe(const QString &devArgs)
{
    emit finished(QStringLiteral("probe"), X410DeviceService::probeDevice(devArgs));
}

void X410DeviceWorker::runCheckNetwork(const QString &devArgs)
{
    emit finished(QStringLiteral("check-network"), X410DeviceService::checkNetwork(devArgs));
}

void X410DeviceWorker::runVerify(const QString &devArgs, double fcHz, double gainDb, double fsHz)
{
    emit finished(QStringLiteral("verify"), X410DeviceService::verifyRx(devArgs, fcHz, gainDb, fsHz));
}

void X410DeviceWorker::runRxRate(const QString &devArgs, double fcHz, double gainDb, double fsHz,
                                  double durationSec, bool probeOnly)
{
    emit finished(QStringLiteral("rx-rate"),
                   X410DeviceService::measureRxRate(devArgs, fcHz, gainDb, fsHz, durationSec, probeOnly));
}
