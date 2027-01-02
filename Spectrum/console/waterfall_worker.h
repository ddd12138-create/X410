#ifndef WATERFALL_WORKER_H
#define WATERFALL_WORKER_H

#include <QObject>
#include <QProcess>
#include <QPixmap>
#include <QJsonObject>
#include <QImage>

struct WaterfallParams {
    QString iqPath;
    QString mode = QStringLiteral("single");
    QString source = QStringLiteral("file");
    QString devArgs;
    bool loop = false;
    bool detect = false;
    double fps = 11.0;
    int frameGap = 48;
    int timeScale = 384;
    int width = 960;
    int height = 480;
    int workers = 4;
    double confThreshold = 30.0;
    QString displayMode = QStringLiteral("rolling");
    QString scrollProfile = QStringLiteral("smooth");
    int inferEvery = 8;
    int detectEvery = 1;
    int yoloEvery = 32;
    int bboxPercentile = 65;
    int jpegQuality = 38;
    double snrMinDb = 3.5;
    // Live box track (bridge three_track defaults)
    QString boxSource = QStringLiteral("energy");
    int boxEvery = 2;
    int yoloBoxEvery = 10;
    double domainIntervalSec = 1.0;
    int domainMaxRows = 768;
    double detectEverySec = 0.50;
    int identityMaxCrops = 3;
    int identityMaxRows = 8192;
    double centerFreqHz = 2.44e9;
    double rxGainDb = 30.0;
    double sampleRateHz = 24.576e6;
};

class WaterfallWorker : public QObject {
    Q_OBJECT
public:
    explicit WaterfallWorker(QObject *parent = nullptr);
    bool isRunning() const;

public slots:
    void start(const WaterfallParams &params);
    void stop();
    void setPaused(bool paused);
    void requestSnapshot();

signals:
    void logMessage(const QString &text);
    void frameReady(const QPixmap &pixmap, const QJsonObject &frameMeta);
    void detectInfo(const QString &json);
    void detectSpectrogram(const QString &json);
    void finished(bool ok);
    void snapshotSaved(const QString &path);

private slots:
    void onReadyReadStdout();
    void onReadyReadStderr();
    void onProcessFinished(int exitCode, QProcess::ExitStatus status);
    void onProcessError(QProcess::ProcessError error);

private:
    enum class FrameBinParse { None, Length, Payload };
    enum class PendingBinary { None, FrameJpeg, ColRaw };

    void sendCommand(const QByteArray &cmd);
    void processStdoutBuffer();
    void handleLine(const QByteArray &line);
    void deliverFrameJpeg(const QByteArray &jpeg);
    void deliverColRaw(const QByteArray &bgr);
    static QString resolveBridgeScript();
    static QString resolveLiveBridgeScript();

    QProcess *m_proc;
    QByteArray m_stdoutBuf;
    bool m_running;
    QJsonObject m_pendingFrameMeta;
    QJsonObject m_pendingColMeta;
    QImage m_waterfallBuffer;
    FrameBinParse m_frameBinParse = FrameBinParse::None;
    PendingBinary m_pendingBinary = PendingBinary::None;
    quint32 m_frameBinExpected = 0;
};

#endif
