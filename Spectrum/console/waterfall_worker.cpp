#include "waterfall_worker.h"

#include <QJsonDocument>
#include <QJsonObject>

#include <QCoreApplication>
#include <QDir>
#include <QFileInfo>
#include <QtEndian>
#include <QPixmap>
#include <QProcessEnvironment>
#include <QStandardPaths>

#include <cstring>

namespace {

QString firstExisting(const QStringList &candidates)
{
    for (const QString &path : candidates) {
        const QFileInfo info(QDir::cleanPath(path));
        if (info.exists() && info.isFile())
            return info.absoluteFilePath();
    }
    return QString();
}

QString resolveSpectrumRoot(); // defined below

/** Prefer Spectrum Windows bridge; fall back to in-tree copies. */
QString resolveBridgePy()
{
    const QString appDir = QCoreApplication::applicationDirPath();
    const QString spectrum = resolveSpectrumRoot();
    QStringList candidates;
    if (!spectrum.isEmpty())
        candidates << spectrum + "/bridge/waterfall_live_bridge.py";
    candidates << appDir + "/../../bridge/waterfall_live_bridge.py";
    candidates << appDir + "/../../../bridge/waterfall_live_bridge.py";
    candidates << QDir::cleanPath(appDir + "/../../../../bridge/waterfall_live_bridge.py");
    candidates << qEnvironmentVariable("SPECTRUM_BRIDGE_PY");
    candidates << qEnvironmentVariable("X410_BRIDGE_PY");
    candidates << QStringLiteral("C:/Users/admin/Desktop/X410/Spectrum/bridge/waterfall_live_bridge.py");
    return firstExisting(candidates);
}

QString resolvePython()
{
    const QString fromEnv = qEnvironmentVariable("SPECTRUM_PYTHON");
    if (!fromEnv.isEmpty() && QFileInfo::exists(fromEnv))
        return fromEnv;
    const QString rfuavPy = qEnvironmentVariable("RFUAV_PYTHON");
    if (!rfuavPy.isEmpty() && QFileInfo::exists(rfuavPy))
        return rfuavPy;

#ifdef Q_OS_WIN
    const QStringList candidates = {
        QStringLiteral("C:/Users/admin/AppData/Local/Programs/Python/Python312/python.exe"),
        QStringLiteral("C:/Users/admin/AppData/Local/Programs/Python/Python311/python.exe"),
        QStringLiteral("C:/Python312/python.exe"),
        QStringLiteral("C:/Python311/python.exe"),
    };
    const QString hit = firstExisting(candidates);
    if (!hit.isEmpty())
        return hit;
    return QStringLiteral("python");
#else
    return QStringLiteral("python3");
#endif
}

QString resolveSpectrumRoot()
{
    const QString env = qEnvironmentVariable("SPECTRUM_ROOT");
    if (!env.isEmpty() && QDir(env).exists())
        return QDir::cleanPath(env);
    const QString appDir = QCoreApplication::applicationDirPath();
    const QStringList candidates = {
        QStringLiteral("C:/Users/admin/Desktop/X410/Spectrum"),
        // build_x410_console/Release -> Spectrum
        QDir::cleanPath(appDir + "/../.."),
        QDir::cleanPath(appDir + "/../../.."),
        appDir + "/../../Spectrum",
        appDir + "/../../../Spectrum",
    };
    for (const QString &p : candidates) {
        const QDir d(QDir::cleanPath(p));
        if (d.exists(QStringLiteral("bridge/waterfall_live_bridge.py"))
            || d.exists(QStringLiteral("RFUAV")))
            return d.absolutePath();
    }
    return QString();
}

QString resolveRfuavRoot()
{
    const QString env = qEnvironmentVariable("RFUAV_ROOT");
    if (!env.isEmpty() && QDir(env).exists())
        return QDir::cleanPath(env);
    const QString spectrum = resolveSpectrumRoot();
    QStringList candidates;
    if (!spectrum.isEmpty())
        candidates << spectrum + "/RFUAV";
    candidates << QStringLiteral("C:/Users/admin/Desktop/X410/Spectrum/RFUAV");
    for (const QString &p : candidates) {
        const QDir d(QDir::cleanPath(p));
        if (d.exists(QStringLiteral("run_waterfall_live.py"))
            || d.exists(QStringLiteral("graphic/StreamingWaterfall.py")))
            return d.absolutePath();
    }
    return QString();
}

} // namespace

WaterfallWorker::WaterfallWorker(QObject *parent)
    : QObject(parent), m_proc(new QProcess(this)), m_running(false)
{
    connect(m_proc, &QProcess::readyReadStandardOutput, this, &WaterfallWorker::onReadyReadStdout);
    connect(m_proc, &QProcess::readyReadStandardError, this, &WaterfallWorker::onReadyReadStderr);
    connect(m_proc, QOverload<int, QProcess::ExitStatus>::of(&QProcess::finished),
            this, &WaterfallWorker::onProcessFinished);
    connect(m_proc, &QProcess::errorOccurred, this, &WaterfallWorker::onProcessError);
}

bool WaterfallWorker::isRunning() const
{
    return m_running;
}

QString WaterfallWorker::resolveBridgeScript()
{
    // Legacy name: now returns the .py bridge path (Windows launches python -u).
    return resolveBridgePy();
}

QString WaterfallWorker::resolveLiveBridgeScript()
{
    return resolveBridgeScript();
}

void WaterfallWorker::start(const WaterfallParams &params)
{
    if (m_running)
        return;

    const bool liveMode = (params.source == QStringLiteral("live"));

    const QString bridgePy = liveMode ? resolveLiveBridgeScript() : resolveBridgeScript();
    if (bridgePy.isEmpty()) {
        emit logMessage(liveMode
                            ? QStringLiteral("Live waterfall bridge script not found.\n")
                            : QStringLiteral("Waterfall bridge .py not found (set SPECTRUM_BRIDGE_PY).\n"));
        emit finished(false);
        return;
    }

    const QString python = resolvePython();
    QStringList args;
    args << QStringLiteral("-u") << bridgePy;

    if (liveMode) {
        args << QStringLiteral("--source") << QStringLiteral("live");
        if (!params.devArgs.trimmed().isEmpty())
            args << QStringLiteral("--dev-args") << params.devArgs.trimmed();
        args << QStringLiteral("--require-uhd");
        args << QStringLiteral("--fc") << QString::number(params.centerFreqHz, 'g', 12);
        args << QStringLiteral("--gain") << QString::number(params.rxGainDb, 'g', 6);
        args << QStringLiteral("--fs") << QString::number(params.sampleRateHz, 'g', 12);
        args << QStringLiteral("--mode") << params.mode;
        args << QStringLiteral("--display-mode") << params.displayMode;
        args << QStringLiteral("--scroll-profile") << params.scrollProfile;
        args << QStringLiteral("--frame-gap") << QString::number(params.frameGap);
        args << QStringLiteral("--fps") << QString::number(params.fps);
        args << QStringLiteral("--time-scale") << QString::number(params.timeScale);
        args << QStringLiteral("--width") << QString::number(params.width);
        args << QStringLiteral("--height") << QString::number(params.height);
        args << QStringLiteral("--workers") << QString::number(params.workers);
        args << QStringLiteral("--jpeg-quality") << QString::number(params.jpegQuality);
        args << QStringLiteral("--frame-inner-only");
        args << QStringLiteral("--device") << QStringLiteral("cpu");
        args << QStringLiteral("--recog-mode") << QStringLiteral("three_track");
        args << QStringLiteral("--box-source") << params.boxSource;
        args << QStringLiteral("--coast-snr") << QStringLiteral("6.5");
        args << QStringLiteral("--energy-min-db") << QStringLiteral("2.5");
        args << QStringLiteral("--box-every") << QString::number(params.boxEvery);
        args << QStringLiteral("--box-max-miss") << QStringLiteral("5");
        args << QStringLiteral("--tail-fraction") << QStringLiteral("0.55");
        args << QStringLiteral("--roi-right-frac") << QStringLiteral("0.75");
        args << QStringLiteral("--box-max-width-frac") << QStringLiteral("0.85");
        args << QStringLiteral("--yolo-box-every") << QString::number(params.yoloBoxEvery);
        args << QStringLiteral("--yolo-box-interval-sec")
             << QString::number(params.domainIntervalSec);
        args << QStringLiteral("--domain-max-rows") << QString::number(params.domainMaxRows);
        args << QStringLiteral("--identity-label-ttl") << QStringLiteral("3");
        args << QStringLiteral("--identity-max-crops")
             << QString::number(params.identityMaxCrops);
        args << QStringLiteral("--identity-max-rows")
             << QString::number(params.identityMaxRows);
        args << QStringLiteral("--project-boxes");
        args << QStringLiteral("--recog-duration") << QStringLiteral("0.1");
        args << QStringLiteral("--recog-nfft") << QStringLiteral("1024");
        args << QStringLiteral("--capture-jpeg-quality") << QStringLiteral("85");
        args << QStringLiteral("--detect-every-sec")
             << QString::number(params.detectEverySec, 'f', 2);
        if (params.boxSource == QStringLiteral("energy")) {
            args << QStringLiteral("--smooth-display");
            args << QStringLiteral("--no-yolo-refine");
        }
        {
            const QString spectrum = resolveSpectrumRoot();
            if (!spectrum.isEmpty()) {
                const QString cla = spectrum + QStringLiteral("/weights/weight/exp1/ResNet50.pth");
                const QString cfg = spectrum + QStringLiteral("/configs/inference_rfuav5.yaml");
                const QString det = spectrum + QStringLiteral("/weights/weight/RFUAV_stage1.pt");
                if (QFileInfo::exists(cla))
                    args << QStringLiteral("--cla-weight") << QDir::toNativeSeparators(cla);
                if (QFileInfo::exists(cfg))
                    args << QStringLiteral("--cfg") << QDir::toNativeSeparators(cfg);
                if (QFileInfo::exists(det))
                    args << QStringLiteral("--det-weight") << QDir::toNativeSeparators(det);
            }
        }
        if (params.detect) {
            args << QStringLiteral("--detect");
            args << QStringLiteral("--conf-threshold") << QString::number(params.confThreshold);
            args << QStringLiteral("--infer-every") << QString::number(params.inferEvery);
            args << QStringLiteral("--detect-every") << QString::number(params.detectEvery);
            args << QStringLiteral("--bbox-percentile") << QString::number(params.bboxPercentile);
            args << QStringLiteral("--snr-min-db") << QString::number(params.snrMinDb);
        }
    } else {
        if (params.source == QStringLiteral("file") && !params.iqPath.trimmed().isEmpty())
            args << QStringLiteral("--iq") << params.iqPath.trimmed();
        args << QStringLiteral("--source") << params.source;
        args << QStringLiteral("--mode") << params.mode;
        args << QStringLiteral("--display-mode") << params.displayMode;
        args << QStringLiteral("--scroll-profile") << params.scrollProfile;
        args << QStringLiteral("--frame-gap") << QString::number(params.frameGap);
        args << QStringLiteral("--fps") << QString::number(params.fps);
        args << QStringLiteral("--time-scale") << QString::number(params.timeScale);
        args << QStringLiteral("--width") << QString::number(params.width);
        args << QStringLiteral("--height") << QString::number(params.height);
        args << QStringLiteral("--workers") << QString::number(params.workers);
        args << QStringLiteral("--conf-threshold") << QString::number(params.confThreshold);
        args << QStringLiteral("--jpeg-quality") << QString::number(params.jpegQuality);
        args << QStringLiteral("--frame-inner-only");
        args << QStringLiteral("--infer-every") << QString::number(params.inferEvery);
        args << QStringLiteral("--detect-every") << QString::number(params.detectEvery);
        args << QStringLiteral("--bbox-percentile") << QString::number(params.bboxPercentile);
        args << QStringLiteral("--snr-min-db") << QString::number(params.snrMinDb);
        args << QStringLiteral("--energy-min-db") << QStringLiteral("2.5");
        args << QStringLiteral("--device") << QStringLiteral("cpu");
        // three_track draws the live box/label overlay on the rolling waterfall.
        // drone_capture only fills the sidebar and leaves the waterfall bare.
        args << QStringLiteral("--recog-mode") << QStringLiteral("three_track");
        args << QStringLiteral("--box-source") << params.boxSource;
        args << QStringLiteral("--coast-snr") << QStringLiteral("6.5");
        args << QStringLiteral("--box-every") << QString::number(params.boxEvery);
        args << QStringLiteral("--box-max-miss") << QStringLiteral("5");
        args << QStringLiteral("--tail-fraction") << QStringLiteral("0.55");
        args << QStringLiteral("--roi-right-frac") << QStringLiteral("0.75");
        args << QStringLiteral("--box-max-width-frac") << QStringLiteral("0.85");
        args << QStringLiteral("--yolo-box-every") << QString::number(params.yoloBoxEvery);
        args << QStringLiteral("--yolo-box-interval-sec")
             << QString::number(params.domainIntervalSec);
        args << QStringLiteral("--domain-max-rows") << QString::number(params.domainMaxRows);
        args << QStringLiteral("--identity-label-ttl") << QStringLiteral("3");
        args << QStringLiteral("--recog-duration") << QStringLiteral("0.1");
        args << QStringLiteral("--recog-nfft") << QStringLiteral("1024");
        args << QStringLiteral("--detect-every-sec")
             << QString::number(params.detectEverySec, 'f', 2);
        args << QStringLiteral("--identity-max-crops")
             << QString::number(params.identityMaxCrops);
        args << QStringLiteral("--identity-max-rows")
             << QString::number(params.identityMaxRows);
        args << QStringLiteral("--project-boxes");
        args << QStringLiteral("--recog-out-w") << QStringLiteral("640");
        args << QStringLiteral("--recog-out-h") << QStringLiteral("480");
        args << QStringLiteral("--capture-jpeg-quality") << QStringLiteral("85");
        if (params.boxSource == QStringLiteral("energy")) {
            args << QStringLiteral("--smooth-display");
            args << QStringLiteral("--no-yolo-refine");
        }
        const QString spectrum = resolveSpectrumRoot();
        if (!spectrum.isEmpty()) {
            const QString cla = spectrum + QStringLiteral("/weights/weight/exp1/ResNet50.pth");
            const QString cfg = spectrum + QStringLiteral("/configs/inference_rfuav5.yaml");
            const QString det = spectrum + QStringLiteral("/weights/weight/RFUAV_stage1.pt");
            if (QFileInfo::exists(cla))
                args << QStringLiteral("--cla-weight") << QDir::toNativeSeparators(cla);
            if (QFileInfo::exists(cfg))
                args << QStringLiteral("--cfg") << QDir::toNativeSeparators(cfg);
            if (QFileInfo::exists(det))
                args << QStringLiteral("--det-weight") << QDir::toNativeSeparators(det);
        }

        if (params.detect)
            args << QStringLiteral("--detect");
        if (params.loop)
            args << QStringLiteral("--loop");
    }

    // Set SPECTRUM_PROFILE_STAGES=1 to get "FRAME pace" / "stage avg" lines in the log pane.
    if (qEnvironmentVariableIntValue("SPECTRUM_PROFILE_STAGES") > 0)
        args << QStringLiteral("--profile-stages");

    QProcessEnvironment env = QProcessEnvironment::systemEnvironment();
    const QString rfuav = resolveRfuavRoot();
    if (!rfuav.isEmpty())
        env.insert(QStringLiteral("RFUAV_ROOT"), rfuav);
    const QString spectrum = resolveSpectrumRoot();
    if (!spectrum.isEmpty()) {
        env.insert(QStringLiteral("SPECTRUM_ROOT"), spectrum);
        env.insert(QStringLiteral("SPECTRUM_CLA_WEIGHT"),
                   spectrum + QStringLiteral("/weights/weight/exp1/ResNet50.pth"));
        env.insert(QStringLiteral("SPECTRUM_CFG"),
                   spectrum + QStringLiteral("/configs/inference_rfuav5.yaml"));
        env.insert(QStringLiteral("SPECTRUM_DET_WEIGHT"),
                   spectrum + QStringLiteral("/weights/weight/RFUAV_stage1.pt"));
    }
    env.insert(QStringLiteral("PYTHONUNBUFFERED"), QStringLiteral("1"));
    env.insert(QStringLiteral("PYTHONNOUSERSITE"), QStringLiteral("1"));
    env.insert(QStringLiteral("OMP_NUM_THREADS"), QStringLiteral("2"));
    env.insert(QStringLiteral("MKL_NUM_THREADS"), QStringLiteral("2"));
    m_proc->setProcessEnvironment(env);

    m_stdoutBuf.clear();
    m_frameBinParse = FrameBinParse::None;
    m_frameBinExpected = 0;
    m_pendingBinary = PendingBinary::None;
    m_pendingFrameMeta = QJsonObject();
    m_pendingColMeta = QJsonObject();
    m_waterfallBuffer = QImage();
    m_running = true;
    emit logMessage(QStringLiteral("Launching %1 bridge via Python (no bash):\n  %2 -u %3\n")
                        .arg(liveMode ? QStringLiteral("live") : QStringLiteral("file"),
                             python,
                             bridgePy));

    m_proc->setProgram(python);
    m_proc->setArguments(args);
    m_proc->setProcessChannelMode(QProcess::SeparateChannels);
    m_proc->start();
}

void WaterfallWorker::stop()
{
    if (!m_running)
        return;
    sendCommand("stop\n");
    if (m_proc->state() != QProcess::NotRunning) {
        m_proc->terminate();
        if (!m_proc->waitForFinished(3000))
            m_proc->kill();
    }
}

void WaterfallWorker::setPaused(bool paused)
{
    sendCommand(paused ? "pause\n" : "resume\n");
}

void WaterfallWorker::requestSnapshot()
{
    sendCommand("snapshot\n");
}

void WaterfallWorker::sendCommand(const QByteArray &cmd)
{
    if (m_proc->state() == QProcess::Running)
        m_proc->write(cmd);
}

void WaterfallWorker::onReadyReadStdout()
{
    m_stdoutBuf.append(m_proc->readAllStandardOutput());
    processStdoutBuffer();
}

namespace {

constexpr quint32 kMaxFrameBinBytes = 16u * 1024u * 1024u;

bool applyWaterfallColumn(QImage *img, int scrollPx, int colW, const QByteArray &bgr, int innerW, int innerH)
{
    if (!img || img->isNull() || img->width() != innerW || img->height() != innerH)
        return false;
    if (colW <= 0 || scrollPx <= 0 || colW > innerW || scrollPx > innerW)
        return false;
    const int expected = colW * innerH * 3;
    if (bgr.size() != expected)
        return false;
    if (img->format() != QImage::Format_BGR888) {
        *img = img->convertToFormat(QImage::Format_BGR888);
    }
    const int bpl = img->bytesPerLine();
    uchar *bits = img->bits();
    const int stripBytes = colW * 3;
    const int shiftBytes = scrollPx * 3;
    const int keepBytes = (innerW - scrollPx) * 3;
    for (int y = 0; y < innerH; ++y) {
        uchar *row = bits + y * bpl;
        if (keepBytes > 0)
            memmove(row, row + shiftBytes, static_cast<size_t>(keepBytes));
        memcpy(row + (innerW - colW) * 3, bgr.constData() + y * stripBytes, static_cast<size_t>(stripBytes));
    }
    return true;
}

} // namespace

void WaterfallWorker::processStdoutBuffer()
{
    for (;;) {
        if (m_frameBinParse == FrameBinParse::Length) {
            if (m_stdoutBuf.size() < 4)
                return;
            const quint32 len = qFromLittleEndian<quint32>(
                reinterpret_cast<const uchar *>(m_stdoutBuf.constData()));
            m_stdoutBuf.remove(0, 4);
            if (len == 0 || len > kMaxFrameBinBytes) {
                emit logMessage(QStringLiteral("Waterfall: invalid binary frame length %1\n").arg(len));
                m_frameBinParse = FrameBinParse::None;
                m_frameBinExpected = 0;
                m_pendingBinary = PendingBinary::None;
                continue;
            }
            m_frameBinExpected = len;
            m_frameBinParse = FrameBinParse::Payload;
        }

        if (m_frameBinParse == FrameBinParse::Payload) {
            if (static_cast<quint32>(m_stdoutBuf.size()) < m_frameBinExpected)
                return;
            const QByteArray payload = m_stdoutBuf.left(static_cast<int>(m_frameBinExpected));
            m_stdoutBuf.remove(0, static_cast<int>(m_frameBinExpected));
            const PendingBinary kind = m_pendingBinary;
            m_frameBinParse = FrameBinParse::None;
            m_frameBinExpected = 0;
            m_pendingBinary = PendingBinary::None;
            if (kind == PendingBinary::ColRaw)
                deliverColRaw(payload);
            else
                deliverFrameJpeg(payload);
            continue;
        }

        const int idx = m_stdoutBuf.indexOf('\n');
        if (idx < 0)
            return;

        QByteArray line = m_stdoutBuf.left(idx).trimmed();
        m_stdoutBuf.remove(0, idx + 1);
        if (!line.isEmpty())
            handleLine(line);
    }
}

void WaterfallWorker::deliverFrameJpeg(const QByteArray &jpeg)
{
    if (jpeg.isEmpty())
        return;
    QPixmap pix;
    if (!pix.loadFromData(jpeg, "JPG") && !pix.loadFromData(jpeg, "JPEG")) {
        emit logMessage(QStringLiteral("Waterfall: FRAME_BIN JPEG decode failed\n"));
        return;
    }
    QImage img = pix.toImage().convertToFormat(QImage::Format_BGR888);
    m_waterfallBuffer = img.copy();
    emit frameReady(QPixmap::fromImage(m_waterfallBuffer), m_pendingFrameMeta);
    m_pendingFrameMeta = QJsonObject();
}

void WaterfallWorker::deliverColRaw(const QByteArray &payload)
{
    const int scrollPxMeta = m_pendingColMeta.value(QStringLiteral("scroll_px")).toInt(0);
    const int colWMeta = m_pendingColMeta.value(QStringLiteral("col_w")).toInt(0);
    const QString fmt = m_pendingColMeta.value(QStringLiteral("fmt")).toString(QStringLiteral("bgr"));
    m_pendingColMeta = QJsonObject();

    if (m_waterfallBuffer.isNull()) {
        emit logMessage(QStringLiteral("Waterfall: COL_BIN before keyframe — ignored\n"));
        return;
    }

    const int innerW = m_waterfallBuffer.width();
    const int innerH = m_waterfallBuffer.height();
    int scrollPx = scrollPxMeta > 0 ? scrollPxMeta : colWMeta;
    if (scrollPx <= 0 || scrollPx > innerW) {
        emit logMessage(QStringLiteral("Waterfall: COL_BIN invalid scroll_px=%1 (ignored)\n").arg(scrollPx));
        return;
    }

    QByteArray bgr;
    int pasteW = colWMeta > 0 ? colWMeta : scrollPx;
    if (fmt == QStringLiteral("jpeg")) {
        QPixmap stripPix;
        if (!stripPix.loadFromData(payload, "JPG") && !stripPix.loadFromData(payload, "JPEG")) {
            emit logMessage(QStringLiteral("Waterfall: COL_BIN JPEG decode failed\n"));
            return;
        }
        QImage strip = stripPix.toImage().convertToFormat(QImage::Format_BGR888);
        pasteW = strip.width();
        if (strip.height() != innerH || pasteW <= 0 || pasteW > innerW) {
            emit logMessage(
                QStringLiteral("Waterfall: COL strip size %1x%2 expected %3x%4\n")
                    .arg(pasteW)
                    .arg(strip.height())
                    .arg(innerW)
                    .arg(innerH));
            return;
        }
        bgr.reserve(pasteW * innerH * 3);
        for (int y = 0; y < innerH; ++y) {
            const uchar *row = strip.constScanLine(y);
            bgr.append(reinterpret_cast<const char *>(row), pasteW * 3);
        }
    } else {
        bgr = payload;
        pasteW = colWMeta > 0 ? colWMeta : scrollPx;
    }

    m_waterfallBuffer.detach();
    if (!applyWaterfallColumn(&m_waterfallBuffer, scrollPx, pasteW, bgr, innerW, innerH)) {
        emit logMessage(QStringLiteral("Waterfall: COL_BIN apply failed (scroll=%1 col=%2)\n")
                            .arg(scrollPx)
                            .arg(pasteW));
        return;
    }
    emit frameReady(QPixmap::fromImage(m_waterfallBuffer), m_pendingFrameMeta);
    m_pendingFrameMeta = QJsonObject();
}

void WaterfallWorker::onReadyReadStderr()
{
    const QByteArray err = m_proc->readAllStandardError();
    if (!err.isEmpty())
        emit logMessage(QString::fromUtf8(err));
}

void WaterfallWorker::handleLine(const QByteArray &line)
{
    const int colon = line.indexOf(':');
    if (colon <= 0)
        return;

    const QByteArray tag = line.left(colon);
    const QByteArray payload = line.mid(colon + 1);

    if (tag == "LOG") {
        emit logMessage(QString::fromUtf8(payload) + "\n");
    } else if (tag == "STATUS") {
        emit logMessage(QString("[waterfall] %1\n").arg(QString::fromUtf8(payload)));
    } else if (tag == "ERROR") {
        emit logMessage(QString("Waterfall error: %1\n").arg(QString::fromUtf8(payload)));
    } else if (tag == "FRAME_META") {
        const QJsonDocument doc = QJsonDocument::fromJson(payload);
        if (doc.isObject())
            m_pendingFrameMeta = doc.object();
    } else if (tag == "FRAME") {
        deliverFrameJpeg(QByteArray::fromBase64(payload));
    } else if (tag == "FRAME_BIN") {
        Q_UNUSED(payload);
        m_pendingBinary = PendingBinary::FrameJpeg;
        m_frameBinParse = FrameBinParse::Length;
    } else if (tag == "COL_META") {
        const QJsonDocument doc = QJsonDocument::fromJson(payload);
        if (doc.isObject())
            m_pendingColMeta = doc.object();
    } else if (tag == "COL_BIN") {
        Q_UNUSED(payload);
        m_pendingBinary = PendingBinary::ColRaw;
        m_frameBinParse = FrameBinParse::Length;
    } else if (tag == "DETECT") {
        emit detectInfo(QString::fromUtf8(payload));
    } else if (tag == "SIGIMG") {
        emit detectSpectrogram(QString::fromUtf8(payload));
    } else if (tag == "CAPTURE") {
        emit detectSpectrogram(QString::fromUtf8(payload));
    } else if (tag == "SNAP") {
        emit snapshotSaved(QString::fromUtf8(payload));
    } else if (tag == "EXIT") {
        emit logMessage(QString("Waterfall exit code %1\n").arg(QString::fromUtf8(payload)));
    }
}

void WaterfallWorker::onProcessFinished(int exitCode, QProcess::ExitStatus status)
{
    Q_UNUSED(status);
    m_running = false;
    emit finished(exitCode == 0);
}

void WaterfallWorker::onProcessError(QProcess::ProcessError error)
{
    if (error == QProcess::FailedToStart) {
        m_running = false;
        emit logMessage(QStringLiteral(
            "Failed to start waterfall bridge. Check Python path / RFUAV env / SPECTRUM_BRIDGE_PY.\n"));
        emit finished(false);
    }
}
