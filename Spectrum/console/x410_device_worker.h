#ifndef X410_DEVICE_WORKER_H
#define X410_DEVICE_WORKER_H

#include <QObject>
#include <QString>

#include "x410_device_service.h"

class X410DeviceWorker : public QObject {
    Q_OBJECT
public:
    explicit X410DeviceWorker(QObject *parent = nullptr);

public slots:
    void runShowIps(const QString &devArgs);
    void runPing(const QString &devArgs);
    void runFind(const QString &devArgs);
    void runProbe(const QString &devArgs);
    void runCheckNetwork(const QString &devArgs);
    void runVerify(const QString &devArgs, double fcHz, double gainDb, double fsHz);
    void runRxRate(const QString &devArgs, double fcHz, double gainDb, double fsHz, double durationSec,
                   bool probeOnly);

signals:
    void finished(const QString &action, X410DeviceServiceResult result);
};

#endif
