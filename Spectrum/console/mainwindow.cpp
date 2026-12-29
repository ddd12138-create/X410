#include "mainwindow.h"
#include "waterfall_worker.h"
#include "x410_device_worker.h"
#include "x410_device_service.h"

#include <QDateTime>
#include <QFileDialog>
#include <QFormLayout>
#include <QHBoxLayout>
#include <QPushButton>
#include <QSplitter>
#include <QDoubleSpinBox>
#include <QSpinBox>
#include <QCheckBox>
#include <QComboBox>
#include <QFont>
#include <QGroupBox>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QScrollArea>
#include <QSizePolicy>
#include <QStatusBar>
#include <QVBoxLayout>
#include <QProcess>
#include <QProcessEnvironment>
#include <QCoreApplication>
#include <QDir>
#include <QFileInfo>
#include <QFrame>
#include <QPainter>
#include <QGridLayout>
#include <QStandardPaths>

#include <algorithm>
#include <QDialog>
#include <QKeyEvent>
#include <QResizeEvent>
#include <QRegExp>

namespace {

constexpr int kWfLeftMargin = 70;
constexpr int kWfTopMargin = 32;
constexpr int kWfBottomMargin = 28;

QPixmap composeWaterfallWithAxes(const QPixmap &inner, const QJsonObject &meta)
{
  if (!meta.value(QStringLiteral("inner")).toBool())
    return inner;

  const int w = inner.width();
  const int h = inner.height();
  if (w < 4 || h < 4)
    return inner;

  const int canvasW = w + kWfLeftMargin;
  const int canvasH = h + kWfTopMargin + kWfBottomMargin;
  QPixmap canvas(canvasW, canvasH);
  canvas.fill(QColor(23, 17, 17));

  QPainter p(&canvas);
  p.setRenderHint(QPainter::TextAntialiasing, true);

  p.drawPixmap(kWfLeftMargin, kWfTopMargin, inner);
  p.setPen(QPen(QColor(61, 54, 48), 1));
  p.drawRect(kWfLeftMargin - 1, kWfTopMargin - 1, w, h);

  const double fsHz = meta.value(QStringLiteral("fs_hz")).toDouble(100e6);
  const double centerHz = meta.value(QStringLiteral("center_freq_hz")).toDouble(2400e6);
  const int frameIdx = meta.value(QStringLiteral("frame_idx")).toInt(0);
  const int totalFrames = meta.value(QStringLiteral("total_frames")).toInt(0);
  const int timeScale = meta.value(QStringLiteral("time_scale")).toInt(384);
  const QString displayMode = meta.value(QStringLiteral("display_mode")).toString(QStringLiteral("rolling"));

  const double fMinMhz = (centerHz - fsHz / 2.0) / 1e6;
  const double fMaxMhz = (centerHz + fsHz / 2.0) / 1e6;
  const QFont tickFont = p.font();
  QFont f = tickFont;
  f.setPointSizeF(8.5);
  p.setFont(f);

  constexpr int numYTicks = 5;
  p.setPen(QColor(180, 180, 180));
  for (int i = 0; i < numYTicks; ++i) {
    const double frac = (numYTicks <= 1) ? 0.0 : static_cast<double>(i) / (numYTicks - 1);
    const double freqMhz = fMaxMhz - frac * (fMaxMhz - fMinMhz);
    const int yPos = kWfTopMargin + static_cast<int>(frac * h);
    const QString label = QString::number(qRound(freqMhz)) + QStringLiteral("M");
    p.drawText(4, yPos + 4, label);
    p.setPen(QColor(100, 100, 100));
    p.drawLine(kWfLeftMargin - 6, yPos, kWfLeftMargin - 1, yPos);
    p.setPen(QColor(180, 180, 180));
  }
  p.setPen(QColor(150, 150, 150));
  p.drawText(4, kWfTopMargin + h / 2, QStringLiteral("Freq (MHz)"));

  int startFrame = 0;
  int currentFrame = timeScale;
  if (displayMode == QStringLiteral("rolling")) {
    startFrame = qMax(0, frameIdx - timeScale);
    currentFrame = frameIdx + 1;
  }
  constexpr int numXTicks = 6;
  for (int i = 0; i < numXTicks; ++i) {
    const double frac = (numXTicks <= 1) ? 0.0 : static_cast<double>(i) / (numXTicks - 1);
    const int xPos = kWfLeftMargin + static_cast<int>(frac * (w - 1));
    int tickVal = 0;
    if (displayMode == QStringLiteral("rolling"))
      tickVal = static_cast<int>(startFrame + frac * (currentFrame - startFrame));
    else
      tickVal = static_cast<int>(frac * timeScale);
    p.setPen(QColor(180, 180, 180));
    p.drawText(xPos - 10, kWfTopMargin - 6, QString::number(tickVal));
    p.setPen(QColor(100, 100, 100));
    p.drawLine(xPos, kWfTopMargin - 1, xPos, kWfTopMargin + 4);
  }
  p.setPen(QColor(150, 150, 150));
  p.drawText(kWfLeftMargin + w / 2 - 18, kWfTopMargin - 10, QStringLiteral("Frame"));

  QString status;
  if (totalFrames > 0)
    status = QStringLiteral("frame %1/%2").arg(frameIdx + 1).arg(totalFrames);
  else
    status = QStringLiteral("frame %1").arg(frameIdx + 1);
  p.setPen(QColor(200, 200, 200));
  p.drawText(kWfLeftMargin + 4, canvasH - 6, status);

  p.end();
  return canvas;
}

} // namespace

class DetectSnapPreviewDialog : public QDialog {
public:
  explicit DetectSnapPreviewDialog(QWidget *parent = nullptr)
      : QDialog(parent), m_imageLabel(new QLabel(this)), m_captionLabel(new QLabel(this))
  {
    setWindowTitle("Detection spectrogram preview");
    QVBoxLayout *lay = new QVBoxLayout(this);
    m_captionLabel->setAlignment(Qt::AlignCenter);
    m_captionLabel->setStyleSheet("color:#7ee787;font-size:15px;font-weight:bold;padding:10px;");
    m_imageLabel->setAlignment(Qt::AlignCenter);
    m_imageLabel->setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Expanding);
    m_imageLabel->setMinimumSize(320, 240);
    m_imageLabel->setStyleSheet("background:#0d1117;border:1px solid #30363d;");
    lay->addWidget(m_captionLabel);
    lay->addWidget(m_imageLabel, 1);
    QPushButton *closeBtn = new QPushButton("Close (Esc)", this);
    connect(closeBtn, &QPushButton::clicked, this, &QDialog::close);
    lay->addWidget(closeBtn);
    setStyleSheet("QDialog{background:#161b22;}");
  }

  void showSnapshot(const QPixmap &pixmap, const QString &caption)
  {
    m_sourcePixmap = pixmap;
    m_captionLabel->setText(caption);
    refreshImage();
    showFullScreen();
    raise();
    activateWindow();
  }

protected:
  void resizeEvent(QResizeEvent *event) override
  {
    QDialog::resizeEvent(event);
    refreshImage();
  }

  void keyPressEvent(QKeyEvent *event) override
  {
    if (event->key() == Qt::Key_Escape)
      close();
    else
      QDialog::keyPressEvent(event);
  }

private:
  QLabel *m_imageLabel;
  QLabel *m_captionLabel;
  QPixmap m_sourcePixmap;

  void refreshImage()
  {
    if (m_sourcePixmap.isNull())
      return;
    const QSize area = m_imageLabel->contentsRect().size();
    if (area.width() < 16 || area.height() < 16)
      return;
    m_imageLabel->setPixmap(m_sourcePixmap.scaled(
        area, Qt::KeepAspectRatio, Qt::SmoothTransformation));
  }
};

static const char *kDefaultDevArgs =
    "type=x4xx,"
    "addr=192.168.10.2,second_addr=192.168.11.2,"
    "third_addr=192.168.12.2,fourth_addr=192.168.13.2";

static QLabel *metricValueLabel(QWidget *parent, const QString &initial = QStringLiteral("—"))
{
    QLabel *l = new QLabel(initial, parent);
    l->setStyleSheet("QLabel{color:#e8e8e8;font-size:14px;font-weight:600;padding:2px 0;}");
    return l;
}

static QLabel *metricTitleLabel(QWidget *parent, const QString &text)
{
    QLabel *l = new QLabel(text, parent);
    l->setStyleSheet("QLabel{color:#9aa0a6;font-size:11px;}");
    return l;
}

static QPlainTextEdit *detailTextEdit(QWidget *parent)
{
    QPlainTextEdit *e = new QPlainTextEdit(parent);
    e->setReadOnly(true);
    e->setMinimumHeight(180);
    QFont mono("Monospace");
    mono.setStyleHint(QFont::TypeWriter);
    e->setFont(mono);
    e->setStyleSheet(
        "QPlainTextEdit{background:#1e1e1e;color:#d4d4d4;border:1px solid #444;padding:8px;}");
    return e;
}

static QLabel *panelLabel(QWidget *p, const char *hint) {
    QLabel *l = new QLabel(hint, p);
    l->setWordWrap(true); l->setMinimumHeight(280);
    l->setStyleSheet("QLabel{background:#252526;color:#ccc;padding:12px;border:1px solid #444;}");
    return l;
}

MainWindow::MainWindow(QWidget *parent)
    : QMainWindow(parent),
      m_waterfall(new WaterfallWorker(this)),
      m_exportProc(new QProcess(this)),
      m_shellProc(new QProcess(this)),
      m_deviceWorker(new X410DeviceWorker()),
      m_deviceThread(new QThread(this)),
      m_deviceOutputLabel(nullptr),
      m_deviceBusy(false),
      m_waterfallPaused(false),
      m_detectSnapIndex(-1),
      m_detectSnapPreview(new DetectSnapPreviewDialog(this))
{
    setWindowTitle("USRP X410 Console (Qt/C++)");
#ifdef X410_OFFLINE_SPECTRUM
    setWindowTitle("X410 Spectrum Console — Windows offline (IQ file)");
#endif
    resize(1200, 780);
    setupUi();
    clearDetectSnapshots();

    m_deviceWorker->moveToThread(m_deviceThread);
    connect(m_deviceThread, &QThread::finished, m_deviceWorker, &QObject::deleteLater);
    connect(m_deviceWorker, &X410DeviceWorker::finished, this, &MainWindow::onDeviceReport);
    m_deviceThread->start();

    connect(m_waterfall, &WaterfallWorker::logMessage, this, &MainWindow::onWaterfallLog);
    connect(m_waterfall, &WaterfallWorker::frameReady, this, &MainWindow::onWaterfallFrame);
    connect(m_waterfall, &WaterfallWorker::detectInfo, this, &MainWindow::onWaterfallDetect);
    connect(m_waterfall, &WaterfallWorker::detectSpectrogram, this, &MainWindow::onDetectSpectrogram);
    connect(m_waterfall, &WaterfallWorker::finished, this, &MainWindow::onWaterfallFinished);
    connect(m_waterfall, &WaterfallWorker::snapshotSaved, this, &MainWindow::onWaterfallSnapshotSaved);
    connect(m_exportProc, &QProcess::readyReadStandardOutput, this, &MainWindow::onExportDemoOutput);
    connect(m_exportProc, &QProcess::readyReadStandardError, this, &MainWindow::onExportDemoOutput);
    connect(m_exportProc, QOverload<int, QProcess::ExitStatus>::of(&QProcess::finished),
            this, &MainWindow::onExportDemoFinished);
    connect(m_shellProc, &QProcess::readyReadStandardOutput, this, &MainWindow::onShellToolOutput);
    connect(m_shellProc, &QProcess::readyReadStandardError, this, &MainWindow::onShellToolOutput);
    connect(m_shellProc, QOverload<int, QProcess::ExitStatus>::of(&QProcess::finished),
            this, &MainWindow::onShellToolFinished);
#ifdef X410_OFFLINE_SPECTRUM
    appendLog("Windows offline Spectrum console (MSVC/Qt5). Live SDR / UHD disabled.\n");
    appendLog("Weights: Spectrum/weights/weight/exp1/ResNet50.pth (5-class HF, not YunZhuo).\n");
    appendLog("Flow: Spectrum tab → pick pack*_0-1s.iq → Enable detection → Start waterfall.\n");
    m_tabs->setCurrentIndex(3); // Spectrum
#else
    appendLog("UI shell ready (C++ UHD device tools).\n");
    appendLog("Tip: Connection tab — Show IPs / IP+Ping / Connect before Live SDR.\n");
#endif
}

MainWindow::~MainWindow()
{
    m_deviceThread->quit();
    m_deviceThread->wait(3000);
}

void MainWindow::setupUi() {
    QWidget *c = new QWidget(this); setCentralWidget(c);
    QVBoxLayout *root = new QVBoxLayout(c);
    QGroupBox *bar = new QGroupBox("Global connection", this);
    QVBoxLayout *bl = new QVBoxLayout(bar);
    QHBoxLayout *ar = new QHBoxLayout();
    ar->addWidget(new QLabel("dev_args:", this));
    m_devArgsEdit = new QLineEdit(kDefaultDevArgs, this);
    ar->addWidget(m_devArgsEdit, 1); bl->addLayout(ar);
    QHBoxLayout *br = new QHBoxLayout();
    const char *lbs[]={"Show IPs","IP+Ping","Connect","Disconnect","Clear log"};
    const char *ids[]={"ShowIPs","PingIPs","Connect","Disconnect","ClearLog"};
    for (int i=0;i<5;i++){ QPushButton *b=new QPushButton(lbs[i],this); QString id=ids[i];
      connect(b,&QPushButton::clicked,this,[this,id](){onPlaceholderAction(id);}); br->addWidget(b);}
    br->addStretch(); bl->addLayout(br); root->addWidget(bar);
    QSplitter *sp = new QSplitter(Qt::Vertical, this);
    m_tabs = new QTabWidget(this);
    m_tabs->addTab(makeConnectionTab(),"Connection");
    m_tabs->addTab(makeVerifyTab(),"Verify");
    m_tabs->addTab(makeRxRateTab(),"RX rate");
    m_tabs->addTab(makeSpectrumTab(),"Spectrum");
    m_tabs->addTab(makeTxRxTab(),"TX/RX");
    m_tabs->addTab(makeToolsTab(),"Tools");
    sp->addWidget(m_tabs);
    QGroupBox *lg = new QGroupBox("Log", this);
    QVBoxLayout *ll = new QVBoxLayout(lg);
    m_logEdit = new QPlainTextEdit(this); m_logEdit->setReadOnly(true); ll->addWidget(m_logEdit);
    sp->addWidget(lg); sp->setStretchFactor(0,4); sp->setStretchFactor(1,2);
    root->addWidget(sp,1);
    statusBar()->showMessage("Ready - UI only");
    setWaterfallControls(false);
}

QWidget* MainWindow::makeConnectionTab(){
  QWidget *w=new QWidget(this); QHBoxLayout *lay=new QHBoxLayout(w);
  QGroupBox *ctrl=new QGroupBox("Connection control",this); QVBoxLayout *cl=new QVBoxLayout(ctrl);
  QFormLayout *f=new QFormLayout();
  m_mgmtIpEdit=new QLineEdit(this);
  m_mgmtIpEdit->setPlaceholderText("optional — 192.168.50.2 if 1GbE mgmt connected");
  m_ch0IpEdit=new QLineEdit("192.168.10.2",this);
  m_ch1IpEdit=new QLineEdit("192.168.11.2",this);
  m_ch2IpEdit=new QLineEdit("192.168.12.2",this);
  m_ch3IpEdit=new QLineEdit("192.168.13.2",this);
  f->addRow("mgmt IP (opt)", m_mgmtIpEdit);
  f->addRow("data CH0 (.2)", m_ch0IpEdit);
  f->addRow("data CH1 (.2)", m_ch1IpEdit);
  f->addRow("data CH2 (.2)", m_ch2IpEdit);
  f->addRow("data CH3 (.2)", m_ch3IpEdit);
  QLabel *hostHint = new QLabel(
      "Host static IP (like Windows): 192.168.10.1 / .11.1 / .12.1 / .13.1\n"
      "Setup: sudo bash x410_console/scripts/setup_x410_network.sh", this);
  hostHint->setWordWrap(true);
  hostHint->setStyleSheet("color:#aaa;font-size:11px;");
  cl->addWidget(hostHint);
  cl->addLayout(f);
  QPushButton *applyBtn=new QPushButton("Apply IPs → dev_args",this);
  connect(applyBtn,&QPushButton::clicked,this,[this](){ syncDevArgsFromConnectionFields(); });
  cl->addWidget(applyBtn);
  QPushButton *b1=new QPushButton("Refresh IPs",this), *b2=new QPushButton("uhd_find_devices",this);
  connect(b1,&QPushButton::clicked,this,[this](){onPlaceholderAction("ConnRefresh");});
  connect(b2,&QPushButton::clicked,this,[this](){onPlaceholderAction("FindDevices");});
  cl->addWidget(b1); cl->addWidget(b2); cl->addStretch(); lay->addWidget(ctrl,1);
  QGroupBox *d=new QGroupBox("Device info display",this); QVBoxLayout *dl=new QVBoxLayout(d);
  m_connDisplayLabel=panelLabel(this,"Connection state, serial, FPGA, find_devices output.");
  dl->addWidget(m_connDisplayLabel); lay->addWidget(d,2); return w;
}
QWidget* MainWindow::makeVerifyTab(){
  QWidget *w=new QWidget(this); QHBoxLayout *lay=new QHBoxLayout(w);
  QGroupBox *ctrl=new QGroupBox("RX Verify (X4_200)",this); QVBoxLayout *cl=new QVBoxLayout(ctrl);
  QLabel *hint=new QLabel("Probe master clock + device max fs, then quick RX capture.", this);
  hint->setWordWrap(true);
  hint->setStyleSheet("QLabel{color:#9aa0a6;font-size:11px;}");
  cl->addWidget(hint);
  QFormLayout *f=new QFormLayout();
  m_verifyFcSpin=new QDoubleSpinBox(this);
  m_verifyFcSpin->setRange(70e6, 6e9);
  m_verifyFcSpin->setValue(2.44e9);
  m_verifyFcSpin->setDecimals(0);
  m_verifyFcSpin->setSuffix(" Hz");
  m_verifyGainSpin=new QDoubleSpinBox(this);
  m_verifyGainSpin->setRange(0.0, 76.0);
  m_verifyGainSpin->setValue(30.0);
  m_verifyGainSpin->setSuffix(" dB");
  m_verifyFsSpin=new QDoubleSpinBox(this);
  m_verifyFsSpin->setRange(1e6, 300e6);
  m_verifyFsSpin->setValue(245.76e6);
  m_verifyFsSpin->setDecimals(0);
  m_verifyFsSpin->setSuffix(" Hz");
  f->addRow("Center freq", m_verifyFcSpin);
  f->addRow("RX gain", m_verifyGainSpin);
  f->addRow("Test sample rate", m_verifyFsSpin);
  cl->addLayout(f);
  QPushButton *r=new QPushButton("Run verify",this);
  connect(r,&QPushButton::clicked,this,[this](){onPlaceholderAction("VerifyRun");});
  cl->addWidget(r); cl->addStretch(); lay->addWidget(ctrl,1);

  QGroupBox *d=new QGroupBox("Verify results",this); QVBoxLayout *dl=new QVBoxLayout(d);
  m_verifyStatusLabel=new QLabel("Ready", this);
  m_verifyStatusLabel->setAlignment(Qt::AlignCenter);
  m_verifyStatusLabel->setMinimumHeight(42);
  m_verifyStatusLabel->setStyleSheet(
      "QLabel{background:#333;color:#ccc;font-size:16px;font-weight:700;border-radius:4px;padding:8px;}");
  dl->addWidget(m_verifyStatusLabel);

  QFrame *metrics=new QFrame(this);
  metrics->setStyleSheet("QFrame{background:#252526;border:1px solid #444;border-radius:4px;}");
  QGridLayout *grid=new QGridLayout(metrics);
  grid->setContentsMargins(12, 10, 12, 10);
  grid->setHorizontalSpacing(18);
  grid->setVerticalSpacing(8);
  m_verifyFpgaValue=metricValueLabel(metrics);
  m_verifyMcrValue=metricValueLabel(metrics);
  m_verifyMaxFsValue=metricValueLabel(metrics);
  m_verifyTestFsValue=metricValueLabel(metrics);
  m_verifyRxValue=metricValueLabel(metrics);
  m_verifyPowerValue=metricValueLabel(metrics);
  grid->addWidget(metricTitleLabel(metrics, "FPGA image"), 0, 0);
  grid->addWidget(m_verifyFpgaValue, 1, 0);
  grid->addWidget(metricTitleLabel(metrics, "Master clock"), 0, 1);
  grid->addWidget(m_verifyMcrValue, 1, 1);
  grid->addWidget(metricTitleLabel(metrics, "Device max fs"), 0, 2);
  grid->addWidget(m_verifyMaxFsValue, 1, 2);
  grid->addWidget(metricTitleLabel(metrics, "Test fs (actual)"), 2, 0);
  grid->addWidget(m_verifyTestFsValue, 3, 0);
  grid->addWidget(metricTitleLabel(metrics, "RX capture"), 2, 1);
  grid->addWidget(m_verifyRxValue, 3, 1);
  grid->addWidget(metricTitleLabel(metrics, "Mean power"), 2, 2);
  grid->addWidget(m_verifyPowerValue, 3, 2);
  dl->addWidget(metrics);

  dl->addWidget(new QLabel("Details", this));
  m_verifyDetailEdit=detailTextEdit(this);
  dl->addWidget(m_verifyDetailEdit, 1);
  lay->addWidget(d,2);
  return w;
}
QWidget* MainWindow::makeRxRateTab(){
  QWidget *w=new QWidget(this); QHBoxLayout *lay=new QHBoxLayout(w);
  QGroupBox *ctrl=new QGroupBox("Max RX rate (X410 master clock)",this); QVBoxLayout *cl=new QVBoxLayout(ctrl);
  m_rxRateProbeOnly=new QCheckBox("Probe only (read clock + UHD max, no streaming)",this);
  cl->addWidget(m_rxRateProbeOnly);
  QPushButton *r=new QPushButton("Measure max rate",this);
  connect(r,&QPushButton::clicked,this,[this](){onPlaceholderAction("RxRateRun");});
  cl->addWidget(r); cl->addStretch(); lay->addWidget(ctrl,1);
  QGroupBox *d=new QGroupBox("Rate display",this); QVBoxLayout *dl=new QVBoxLayout(d);
  m_rxRateDisplayLabel=panelLabel(this,"Master clock, UHD max rate, sustained Msps.");
  dl->addWidget(m_rxRateDisplayLabel); lay->addWidget(d,2); return w;
}
QWidget* MainWindow::makeSpectrumTab(){
  QWidget *w=new QWidget(this); QHBoxLayout *lay=new QHBoxLayout(w);
  QWidget *left=new QWidget(this); QVBoxLayout *leftLay=new QVBoxLayout(left);
  QGroupBox *sweep=new QGroupBox("Stitched sweep",this); QVBoxLayout *sl=new QVBoxLayout(sweep);
  QPushButton *r=new QPushButton("Start sweep",this), *s=new QPushButton("Stop",this);
  connect(r,&QPushButton::clicked,this,[this](){onPlaceholderAction("SpectrumRun");});
  connect(s,&QPushButton::clicked,this,[this](){onPlaceholderAction("SpectrumStop");});
  sl->addWidget(r); sl->addWidget(s); leftLay->addWidget(sweep);
  QGroupBox *wf=new QGroupBox("RFUAV Waterfall Live",this); QVBoxLayout *wl=new QVBoxLayout(wf);
  QHBoxLayout *srcRow=new QHBoxLayout();
  srcRow->addWidget(new QLabel("Source:", this));
  m_wfSourceFile=new QRadioButton("IQ file", this);
  m_wfSourceLive=new QRadioButton("Live SDR (X410)", this);
#ifdef X410_OFFLINE_SPECTRUM
  m_wfSourceFile->setChecked(true);
  m_wfSourceLive->setEnabled(false);
  m_wfSourceLive->setToolTip("Disabled in Windows offline Spectrum build (no UHD)");
#else
  m_wfSourceLive->setChecked(true);
#endif
  srcRow->addWidget(m_wfSourceFile);
  srcRow->addWidget(m_wfSourceLive);
  srcRow->addStretch();
  wl->addLayout(srcRow);
  connect(m_wfSourceFile, &QRadioButton::toggled, this, &MainWindow::onSourceChanged);
  connect(m_wfSourceLive, &QRadioButton::toggled, this, &MainWindow::onSourceChanged);
  QHBoxLayout *iqRow=new QHBoxLayout();
  iqRow->addWidget(new QLabel("IQ file:", this));
  m_wfIqEdit=new QLineEdit(this);
#ifdef X410_OFFLINE_SPECTRUM
  m_wfIqEdit->setPlaceholderText("IQ_dataset/RFUAV/.../pack*_0-1s.iq");
  {
    const QStringList iqCandidates = {
      QStringLiteral("C:/Users/admin/Desktop/X410/IQ_dataset/RFUAV/DJIMINI4PRO/DJI MINI4 PRO/VTSBW=10/pack1_0-1s.iq"),
      QStringLiteral("C:/Users/admin/Desktop/X410/IQ_dataset/RFUAV/DJIMAVIC3PRO/DJI MAVIC3 PRO/VTSBW=10/pack1_0-1s.iq"),
      QStringLiteral("C:/Users/admin/Desktop/X410/IQ_dataset/RFUAV/DJIMINI3/DJI MINI3/VTSBW=10/pack2_0-1s.iq"),
    };
    for (const QString &cand : iqCandidates) {
      if (QFileInfo::exists(cand)) { m_wfIqEdit->setText(cand); break; }
    }
  }
#else
  m_wfIqEdit->setPlaceholderText("auto-pick from rfuav/example/source");
#endif
  iqRow->addWidget(m_wfIqEdit, 1);
  QPushButton *browse=new QPushButton("Browse", this);
  connect(browse, &QPushButton::clicked, this, &MainWindow::onWaterfallBrowseIq);
  iqRow->addWidget(browse); wl->addLayout(iqRow);
  QFormLayout *paramForm=new QFormLayout();
  m_wfFpsSpin=new QDoubleSpinBox(this);
  m_wfFpsSpin->setRange(1.0, 30.0); m_wfFpsSpin->setValue(11.0); m_wfFpsSpin->setSingleStep(1.0);
  paramForm->addRow("FPS:", m_wfFpsSpin);
  m_wfConfSpin=new QDoubleSpinBox(this);
  m_wfConfSpin->setRange(0.0, 100.0); m_wfConfSpin->setValue(30.0);
  paramForm->addRow("Conf %:", m_wfConfSpin);
  m_wfFrameGapSpin=new QSpinBox(this);
  m_wfFrameGapSpin->setRange(32, 4096); m_wfFrameGapSpin->setValue(48);
  paramForm->addRow("Scroll step (IQ file):", m_wfFrameGapSpin);
  m_wfTimeScaleSpin=new QSpinBox(this);
  m_wfTimeScaleSpin->setRange(128, 2048); m_wfTimeScaleSpin->setValue(384);
  paramForm->addRow("History:", m_wfTimeScaleSpin);
  m_wfInferEverySpin=new QSpinBox(this);
  m_wfInferEverySpin->setRange(1, 10); m_wfInferEverySpin->setValue(8);
  paramForm->addRow("Infer every:", m_wfInferEverySpin);
  m_wfFcSpin=new QDoubleSpinBox(this);
  m_wfFcSpin->setRange(70e6, 6e9);
  m_wfFcSpin->setValue(2.44e9);
  m_wfFcSpin->setDecimals(0);
  m_wfFcSpin->setSuffix(" Hz");
  paramForm->addRow("Center freq (Live):", m_wfFcSpin);
  m_wfGainSpin=new QDoubleSpinBox(this);
  m_wfGainSpin->setRange(0.0, 76.0);
  m_wfGainSpin->setValue(30.0);
  m_wfGainSpin->setSuffix(" dB");
  paramForm->addRow("RX gain (Live):", m_wfGainSpin);
  m_wfFsSpin=new QDoubleSpinBox(this);
  m_wfFsSpin->setRange(1e6, 300e6);
  m_wfFsSpin->setValue(245.76e6);
  m_wfFsSpin->setDecimals(0);
  m_wfFsSpin->setSuffix(" Hz");
  paramForm->addRow("Sample rate (Live):", m_wfFsSpin);
  m_wfPresetCombo=new QComboBox(this);
  m_wfPresetCombo->addItems({"Balanced", "Fast", "Custom"});
  m_wfPresetCombo->setCurrentIndex(0);
  paramForm->addRow("Detect preset:", m_wfPresetCombo);
  connect(m_wfPresetCombo, QOverload<int>::of(&QComboBox::currentIndexChanged),
          this, &MainWindow::onDetectionPresetChanged);
  wl->addLayout(paramForm);
  QHBoxLayout *modeRow=new QHBoxLayout();
  modeRow->addWidget(new QLabel("Mode:", this));
  m_wfModeCombo=new QComboBox(this);
  m_wfModeCombo->addItems({"single", "two_stage"});
  m_wfModeCombo->setCurrentIndex(0);
  modeRow->addWidget(m_wfModeCombo);
  m_wfDetectCheck=new QCheckBox("Enable detection", this);
#ifdef X410_OFFLINE_SPECTRUM
  m_wfDetectCheck->setChecked(true);
#else
  m_wfDetectCheck->setChecked(false);
#endif
  modeRow->addWidget(m_wfDetectCheck);
  m_wfLoopCheck=new QCheckBox("Loop IQ", this);
  m_wfLoopCheck->setChecked(true);
  modeRow->addWidget(m_wfLoopCheck);
  modeRow->addStretch(); wl->addLayout(modeRow);
  onSourceChanged();
  QHBoxLayout *btnRow=new QHBoxLayout();
  m_wfStartBtn=new QPushButton("Start waterfall", this);
  m_wfPauseBtn=new QPushButton("Pause", this);
  m_wfStopBtn=new QPushButton("Stop", this);
  m_wfSnapBtn=new QPushButton("Save snapshot", this);
  m_wfExportBtn=new QPushButton("Export demo video", this);
  connect(m_wfStartBtn, &QPushButton::clicked, this, &MainWindow::onWaterfallStart);
  connect(m_wfPauseBtn, &QPushButton::clicked, this, &MainWindow::onWaterfallPause);
  connect(m_wfStopBtn, &QPushButton::clicked, this, &MainWindow::onWaterfallStop);
  connect(m_wfSnapBtn, &QPushButton::clicked, this, &MainWindow::onWaterfallSnapshot);
  connect(m_wfExportBtn, &QPushButton::clicked, this, &MainWindow::onExportDemoVideo);
  btnRow->addWidget(m_wfStartBtn); btnRow->addWidget(m_wfPauseBtn);
  btnRow->addWidget(m_wfStopBtn); btnRow->addWidget(m_wfSnapBtn);
  btnRow->addWidget(m_wfExportBtn);
  wl->addLayout(btnRow); leftLay->addWidget(wf);

  QGroupBox *sigGallery = new QGroupBox("Detected signal spectrograms", this);
  QVBoxLayout *gl = new QVBoxLayout(sigGallery);
  m_detectSnapCaption = new QLabel("No captures yet", this);
  m_detectSnapCaption->setWordWrap(true);
  m_detectSnapCaption->setStyleSheet("color:#aaa;font-size:11px;");
  gl->addWidget(m_detectSnapCaption);
  m_detectSnapLabel = new QLabel("Enable detection — one spectrogram per second", this);
  m_detectSnapLabel->setMinimumHeight(150);
  m_detectSnapLabel->setAlignment(Qt::AlignCenter);
  m_detectSnapLabel->setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Expanding);
  m_detectSnapLabel->setStyleSheet(
      "QLabel{background:#0d1117;color:#888;border:1px solid #30363d;padding:4px;}");
  gl->addWidget(m_detectSnapLabel, 1);
  QHBoxLayout *snapNav = new QHBoxLayout();
  m_detectSnapPrevBtn = new QPushButton("<", this);
  m_detectSnapNextBtn = new QPushButton(">", this);
  m_detectSnapPrevBtn->setFixedWidth(34);
  m_detectSnapNextBtn->setFixedWidth(34);
  m_detectSnapIndexLabel = new QLabel("0 / 0", this);
  m_detectSnapExpandBtn = new QPushButton("放大预览", this);
  m_detectSnapExpandBtn->setToolTip("全屏放大当前检测频谱图");
  snapNav->addWidget(m_detectSnapPrevBtn);
  snapNav->addWidget(m_detectSnapIndexLabel);
  snapNav->addWidget(m_detectSnapNextBtn);
  snapNav->addStretch();
  snapNav->addWidget(m_detectSnapExpandBtn);
  gl->addLayout(snapNav);
  connect(m_detectSnapPrevBtn, &QPushButton::clicked, this, &MainWindow::onDetectSnapPrev);
  connect(m_detectSnapNextBtn, &QPushButton::clicked, this, &MainWindow::onDetectSnapNext);
  connect(m_detectSnapExpandBtn, &QPushButton::clicked, this, &MainWindow::onDetectSnapExpand);
  leftLay->addWidget(sigGallery, 1);

  QScrollArea *scroll=new QScrollArea(this);
  scroll->setWidgetResizable(true); scroll->setWidget(left); scroll->setMinimumWidth(300);
  lay->addWidget(scroll,1);
  QGroupBox *d=new QGroupBox("Spectrum / waterfall display",this); QVBoxLayout *dl=new QVBoxLayout(d);
  m_detectLabel=new QLabel("Detection: —", this);
  m_detectLabel->setFixedHeight(28);
  m_detectLabel->setSizePolicy(QSizePolicy::Preferred, QSizePolicy::Fixed);
  m_detectLabel->setStyleSheet("QLabel{color:#7ee787;font-weight:bold;padding:2px 4px;}");
  dl->addWidget(m_detectLabel);
  m_spectrumDisplayLabel=new QLabel("RFUAV waterfall preview",this);
  m_spectrumDisplayLabel->setMinimumHeight(420);
  m_spectrumDisplayLabel->setMinimumWidth(640);
  m_spectrumDisplayLabel->setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Expanding);
  m_spectrumDisplayLabel->setAlignment(Qt::AlignCenter);
  m_spectrumDisplayLabel->setScaledContents(false);
  m_spectrumDisplayLabel->setStyleSheet("QLabel{background:#0d1117;color:#7ee787;border:2px solid #30363d;padding:0px;margin:0px;}");
  dl->addWidget(m_spectrumDisplayLabel,1); lay->addWidget(d,2); return w;
}
QWidget* MainWindow::makeTxRxTab(){
  QWidget *w=new QWidget(this); QHBoxLayout *lay=new QHBoxLayout(w);
  QGroupBox *ctrl=new QGroupBox("TX/RX",this); QVBoxLayout *cl=new QVBoxLayout(ctrl);
  QComboBox *m=new QComboBox(this); m->addItems({"run.py","receive.py","WIFI.py"});
  cl->addWidget(m);
  QPushButton *st=new QPushButton("Start",this), *sp=new QPushButton("Stop",this);
  connect(st,&QPushButton::clicked,this,[this](){onPlaceholderAction("TxRxStart");});
  connect(sp,&QPushButton::clicked,this,[this](){onPlaceholderAction("TxRxStop");});
  cl->addWidget(st); cl->addWidget(sp); cl->addStretch(); lay->addWidget(ctrl,1);
  QGroupBox *d=new QGroupBox("IQ display",this); QVBoxLayout *dl=new QVBoxLayout(d);
  m_txRxDisplayLabel=panelLabel(this,"Time-domain IQ, power stats.");
  dl->addWidget(m_txRxDisplayLabel); lay->addWidget(d,2); return w;
}
QWidget* MainWindow::makeToolsTab(){
  QWidget *w=new QWidget(this); QHBoxLayout *lay=new QHBoxLayout(w);
  QGroupBox *ctrl=new QGroupBox("Tools",this); QVBoxLayout *cl=new QVBoxLayout(ctrl);
  const char *lbs[]={"Net setup","FPGA images","Load FPGA","Plot CSV","Open project"};
  const char *ids[]={"NetSetup","FpgaImages","FpgaLoad","PlotCsv","OpenProject"};
  for(int i=0;i<5;i++){ QPushButton *b=new QPushButton(lbs[i],this); QString id=ids[i];
    connect(b,&QPushButton::clicked,this,[this,id](){onPlaceholderAction(id);}); cl->addWidget(b);}
  cl->addStretch(); lay->addWidget(ctrl,1);
  QGroupBox *d=new QGroupBox("Tool output",this); QVBoxLayout *dl=new QVBoxLayout(d);
  m_toolsDisplayLabel=panelLabel(this,"Shell output, FPGA progress.");
  dl->addWidget(m_toolsDisplayLabel); lay->addWidget(d,2); return w;
}
void MainWindow::appendLog(const QString &t){
  m_logEdit->appendPlainText(QString("[%1] %2").arg(QDateTime::currentDateTime().toString("HH:mm:ss"), t.trimmed()));
}
void MainWindow::setWaterfallControls(bool running){
  m_wfStartBtn->setEnabled(!running);
  m_wfPauseBtn->setEnabled(running);
  m_wfStopBtn->setEnabled(running);
  m_wfSnapBtn->setEnabled(running);
  m_wfIqEdit->setEnabled(!running && m_wfSourceFile->isChecked());
  m_wfModeCombo->setEnabled(!running);
  m_wfDetectCheck->setEnabled(!running);
  m_wfLoopCheck->setEnabled(!running && m_wfSourceFile->isChecked());
  m_wfLoopCheck->setVisible(m_wfSourceFile->isChecked());
  m_wfSourceFile->setEnabled(!running);
  m_wfSourceLive->setEnabled(!running);
  m_wfFpsSpin->setEnabled(!running);
  m_wfConfSpin->setEnabled(!running);
  m_wfFrameGapSpin->setEnabled(!running);
  m_wfTimeScaleSpin->setEnabled(!running);
  m_wfInferEverySpin->setEnabled(!running);
  m_wfPresetCombo->setEnabled(!running);
  m_wfFcSpin->setEnabled(!running && m_wfSourceLive->isChecked());
  m_wfGainSpin->setEnabled(!running && m_wfSourceLive->isChecked());
  m_wfFsSpin->setEnabled(!running && m_wfSourceLive->isChecked());
  m_wfExportBtn->setEnabled(!running && m_exportProc->state() == QProcess::NotRunning);
}
void MainWindow::onSourceChanged(){
  const bool fileMode = m_wfSourceFile->isChecked();
  const bool running = m_waterfall->isRunning();
  m_wfIqEdit->setEnabled(fileMode && !running);
  m_wfLoopCheck->setEnabled(fileMode && !running);
  m_wfLoopCheck->setVisible(fileMode);
  if (!running && m_wfSourceLive->isChecked()) {
    m_wfFcSpin->setValue(m_verifyFcSpin->value());
    m_wfGainSpin->setValue(m_verifyGainSpin->value());
  }
  m_wfFrameGapSpin->setEnabled(fileMode && !running);
  m_wfModeCombo->setEnabled(fileMode && !running);
  m_wfConfSpin->setEnabled(!running);
  m_wfInferEverySpin->setEnabled(!running);
  m_wfPresetCombo->setEnabled(!running);
  m_wfFcSpin->setEnabled(!fileMode && !running);
  m_wfGainSpin->setEnabled(!fileMode && !running);
  m_wfFsSpin->setEnabled(!fileMode && !running);
  if (!fileMode && !running)
    m_wfDetectCheck->setToolTip("Live X410: energy bbox + ResNet (caps FPS at 6)");
}
void MainWindow::onWaterfallBrowseIq(){
  const QString path = QFileDialog::getOpenFileName(this, "Select IQ file", QString(), "IQ files (*.iq);;All files (*.*)");
  if (!path.isEmpty()) m_wfIqEdit->setText(path);
}
void MainWindow::onWaterfallStart(){
  if (m_waterfall->isRunning()) return;
  if (m_wfSourceLive->isChecked() && m_deviceBusy) {
    appendLog("Live SDR: wait for Verify / device operation to finish (X410 can only have one UHD session).\n");
    statusBar()->showMessage("Device busy — stop Verify first", 5000);
    return;
  }
  m_tabs->setCurrentIndex(3);
  m_waterfallPaused = false;
  m_wfPauseBtn->setText("Pause");
  setWaterfallControls(true);
  statusBar()->showMessage("RFUAV waterfall running");
  WaterfallParams params;
  params.iqPath = m_wfIqEdit->text();
  params.mode = m_wfModeCombo->currentText();
  params.source = m_wfSourceLive->isChecked() ? QStringLiteral("live") : QStringLiteral("file");
  params.devArgs = m_devArgsEdit->text().trimmed();
  if (params.devArgs.isEmpty())
    syncDevArgsFromConnectionFields();
  params.devArgs = m_devArgsEdit->text().trimmed();
  params.loop = m_wfLoopCheck->isChecked();
  params.detect = m_wfDetectCheck->isChecked();
  params.fps = m_wfFpsSpin->value();
  params.frameGap = m_wfFrameGapSpin->value();
  params.timeScale = m_wfTimeScaleSpin->value();
  params.confThreshold = m_wfConfSpin->value();
  params.inferEvery = m_wfInferEverySpin->value();
  params.centerFreqHz = m_wfFcSpin->value();
  params.rxGainDb = m_wfGainSpin->value();
  params.sampleRateHz = m_wfFsSpin->value();
  params.detectEvery = 1;
  params.yoloEvery = 32;
  params.workers = 4;
  params.snrMinDb = 3.5;
  // Balanced→smooth, Fast→demo, Custom→smooth (gap/fps/timeScale already from spins).
  // Fast trades detect cadence for scroll fluency; Balanced keeps detection lively.
  const int preset = m_wfPresetCombo->currentIndex();
  if (preset == 1) {
    params.scrollProfile = QStringLiteral("demo");
    params.bboxPercentile = 68;
    params.boxEvery = 2;
    params.yoloBoxEvery = 12;
    params.domainIntervalSec = 1.20;
    params.detectEverySec = 1.20;
    params.identityMaxCrops = 2;
  } else {
    params.scrollProfile = QStringLiteral("smooth");
    params.bboxPercentile = 65;
    params.boxEvery = 2;
    params.yoloBoxEvery = 10;
    params.domainIntervalSec = 1.00;
    params.detectEverySec = 0.90;
    params.identityMaxCrops = 3;
  }
  if (params.detect) {
    params.jpegQuality = qMin(params.jpegQuality, 48);
  }
  if (params.detect) {
    // Align with bridge: allow smooth/demo up to 12 FPS (was hard-capped at 6).
    params.fps = qMin(params.fps, 12.0);
    statusBar()->showMessage(
        QString("RFUAV waterfall + detection (labels every %1 frames, %2 FPS)")
            .arg(params.inferEvery)
            .arg(params.fps, 0, 'f', 1));
  } else if (params.source == QStringLiteral("live")) {
    statusBar()->showMessage("Live SDR wall-clock waterfall");
  }
  clearDetectSnapshots();
  m_waterfall->start(params);
  if (params.source == QStringLiteral("live")) {
    appendLog("Starting X410 live waterfall (wall-clock UHD)...\n");
    appendLog(QString("  dev_args: %1\n").arg(params.devArgs));
    appendLog(QString("  fc=%1 MHz  gain=%2 dB  fs=%3 Msps\n")
                  .arg(params.centerFreqHz / 1e6, 0, 'f', 2)
                  .arg(params.rxGainDb, 0, 'f', 1)
                  .arg(params.sampleRateHz / 1e6, 0, 'f', 1));
    if (!params.detect)
      appendLog("Tip: disable detection for smoother live refresh (up to 10 FPS).\n");
  } else {
    appendLog(params.detect
                  ? QString("Starting RFUAV waterfall with detection (infer every %1)...\n")
                        .arg(params.inferEvery)
                  : "Starting RFUAV waterfall (display only)...\n");
  }
}
void MainWindow::onWaterfallPause(){
  if (!m_waterfall->isRunning()) return;
  m_waterfallPaused = !m_waterfallPaused;
  m_waterfall->setPaused(m_waterfallPaused);
  m_wfPauseBtn->setText(m_waterfallPaused ? "Resume" : "Pause");
  appendLog(m_waterfallPaused ? "Waterfall paused.\n" : "Waterfall resumed.\n");
}
void MainWindow::onWaterfallStop(){
  if (!m_waterfall->isRunning()) return;
  m_waterfall->stop();
  appendLog("Stopping waterfall...\n");
}
void MainWindow::onWaterfallSnapshot(){
  if (!m_waterfall->isRunning()) return;
  m_waterfall->requestSnapshot();
}
void MainWindow::onWaterfallFrame(const QPixmap &pixmap, const QJsonObject &frameMeta){
  const QPixmap composed = composeWaterfallWithAxes(pixmap, frameMeta);
  const QSize target = m_spectrumDisplayLabel->contentsRect().size();
  if (target.width() < 8 || target.height() < 8)
    return;
  const bool upscale =
      target.width() > composed.width() || target.height() > composed.height();
  const Qt::TransformationMode mode =
      upscale ? Qt::FastTransformation : Qt::SmoothTransformation;
  if (composed.size() == target) {
    m_spectrumDisplayLabel->setPixmap(composed);
    m_spectrumPixmapSize = target;
    m_lastFrameSize = composed.size();
    return;
  }
  if (m_spectrumPixmapSize != target)
    m_spectrumPixmapSize = target;
  m_scaledSpectrumPixmap = composed.scaled(
      target, Qt::KeepAspectRatio, mode);
  m_lastFrameSize = composed.size();
  m_spectrumDisplayLabel->setPixmap(m_scaledSpectrumPixmap);
}

void MainWindow::clearDetectSnapshots()
{
  m_detectSnapshots.clear();
  m_detectSnapIndex = -1;
  updateDetectSnapView();
}

void MainWindow::appendDetectSnapshot(const QPixmap &pixmap, const QString &label, double prob, int trackId)
{
  DetectSnapshotItem item;
  item.pixmap = pixmap;
  item.label = label;
  item.prob = prob;
  item.trackId = trackId;
  m_detectSnapshots.append(item);
  const int maxSnaps = 200;
  if (m_detectSnapshots.size() > maxSnaps)
    m_detectSnapshots.remove(0, m_detectSnapshots.size() - maxSnaps);
  m_detectSnapIndex = m_detectSnapshots.size() - 1;
  updateDetectSnapView();
}

void MainWindow::updateDetectSnapView()
{
  if (m_detectSnapshots.isEmpty()) {
    m_detectSnapIndex = -1;
    m_detectSnapLabel->setPixmap(QPixmap());
    m_detectSnapLabel->setText("Enable detection — one spectrogram per second");
    m_detectSnapIndexLabel->setText("0 / 0");
    m_detectSnapCaption->setText("No captures yet");
    m_detectSnapPrevBtn->setEnabled(false);
    m_detectSnapNextBtn->setEnabled(false);
    m_detectSnapExpandBtn->setEnabled(false);
    return;
  }
  if (m_detectSnapIndex < 0 || m_detectSnapIndex >= m_detectSnapshots.size())
    m_detectSnapIndex = m_detectSnapshots.size() - 1;

  const DetectSnapshotItem &item = m_detectSnapshots.at(m_detectSnapIndex);
  const QSize view = m_detectSnapLabel->contentsRect().size();
  const QPixmap scaled = item.pixmap.scaled(
      view, Qt::KeepAspectRatio, Qt::SmoothTransformation);
  m_detectSnapLabel->setText(QString());
  m_detectSnapLabel->setPixmap(scaled);
  m_detectSnapIndexLabel->setText(
      QString("%1 / %2").arg(m_detectSnapIndex + 1).arg(m_detectSnapshots.size()));
  m_detectSnapCaption->setText(
      QString("%1  %2%  track #%3").arg(item.label).arg(item.prob, 0, 'f', 0).arg(item.trackId));
  const bool multi = m_detectSnapshots.size() > 1;
  m_detectSnapPrevBtn->setEnabled(multi);
  m_detectSnapNextBtn->setEnabled(multi);
  m_detectSnapExpandBtn->setEnabled(true);
}

void MainWindow::onDetectSnapExpand()
{
  if (m_detectSnapIndex < 0 || m_detectSnapIndex >= m_detectSnapshots.size())
    return;
  const DetectSnapshotItem &item = m_detectSnapshots.at(m_detectSnapIndex);
  const QString caption = QString("%1  %2%  track #%3  (%4 / %5)")
                              .arg(item.label)
                              .arg(item.prob, 0, 'f', 0)
                              .arg(item.trackId)
                              .arg(m_detectSnapIndex + 1)
                              .arg(m_detectSnapshots.size());
  m_detectSnapPreview->showSnapshot(item.pixmap, caption);
}

void MainWindow::onDetectSpectrogram(const QString &json)
{
  const QJsonDocument doc = QJsonDocument::fromJson(json.toUtf8());
  if (!doc.isObject())
    return;
  const QJsonObject obj = doc.object();
  const QByteArray jpeg = QByteArray::fromBase64(obj.value("jpeg").toString().toLatin1());
  QPixmap pix;
  if (!pix.loadFromData(jpeg, "JPG"))
    return;
  appendDetectSnapshot(
      pix,
      obj.value("label").toString(),
      obj.value("prob").toDouble(),
      obj.value("track_id").toInt());
}

void MainWindow::onDetectSnapPrev()
{
  if (m_detectSnapshots.isEmpty())
    return;
  m_detectSnapIndex = (m_detectSnapIndex - 1 + m_detectSnapshots.size()) % m_detectSnapshots.size();
  updateDetectSnapView();
}

void MainWindow::onDetectSnapNext()
{
  if (m_detectSnapshots.isEmpty())
    return;
  m_detectSnapIndex = (m_detectSnapIndex + 1) % m_detectSnapshots.size();
  updateDetectSnapView();
}

void MainWindow::onWaterfallDetect(const QString &json)
{
  const QJsonDocument doc = QJsonDocument::fromJson(json.toUtf8());
  if (!doc.isObject()) {
    m_detectLabel->setText(QString("Detection: %1").arg(json.left(120)));
    return;
  }
  const QJsonObject obj = doc.object();
  const double energy = obj.value("energy_db").toDouble();

  if (obj.contains("detections") && obj.value("detections").isArray()) {
    const QJsonArray arr = obj.value("detections").toArray();
    if (arr.isEmpty()) {
      m_detectLabel->setText("Detection: scanning…");
      return;
    }
    QStringList parts;
    for (int i = 0; i < arr.size(); ++i) {
      if (i >= 3)
        break;
      const QJsonObject d = arr.at(i).toObject();
      const QString label = d.value("label").toString();
      const double prob = d.value("prob").toDouble();
      if (!label.isEmpty())
        parts << QString("%1 %2%").arg(label).arg(prob, 0, 'f', 0);
    }
    QString summary = parts.join(", ");
    if (arr.size() > 3)
      summary += ", …";
    m_detectLabel->setText(
        QString("Detection: %1 target(s) — %2  E=%3dB")
            .arg(arr.size())
            .arg(summary)
            .arg(energy, 0, 'f', 1));
    return;
  }

  const QString label = obj.value("label").toString();
  const double prob = obj.value("prob").toDouble();
  if (label.isEmpty()) {
    m_detectLabel->setText("Detection: scanning…");
    return;
  }
  m_detectLabel->setText(
      QString("Detection: %1  %2%  E=%3dB")
          .arg(label)
          .arg(prob, 0, 'f', 0)
          .arg(energy, 0, 'f', 1));
}

void MainWindow::onWaterfallLog(const QString &text){ appendLog(text); }
void MainWindow::onWaterfallFinished(bool ok){
  setWaterfallControls(false);
  m_waterfallPaused = false;
  m_wfPauseBtn->setText("Pause");
  statusBar()->showMessage(ok ? "Waterfall finished" : "Waterfall stopped with errors", 4000);
}
void MainWindow::onWaterfallSnapshotSaved(const QString &path){
  appendLog(QString("Snapshot saved: %1\n").arg(path));
}

static QString firstExistingFile(const QStringList &candidates)
{
  for (const QString &path : candidates) {
    const QFileInfo info(QDir::cleanPath(path));
    if (info.exists() && info.isFile())
      return info.absoluteFilePath();
  }
  return QString();
}

static QString resolveExportScript()
{
  return firstExistingFile({
      QCoreApplication::applicationDirPath() + "/../scripts/export_demo.sh",
      QCoreApplication::applicationDirPath() + "/../../scripts/export_demo.sh",
  });
}

static QString resolveExportPy()
{
  const QString appDir = QCoreApplication::applicationDirPath();
  return firstExistingFile({
      qEnvironmentVariable("SPECTRUM_EXPORT_PY"),
      // Spectrum/build_x410_console/Release → Spectrum/tools/
      appDir + "/../../tools/export_demo_video.py",
      appDir + "/../../../tools/export_demo_video.py",
      QStringLiteral("C:/Users/admin/Desktop/X410/Spectrum/tools/export_demo_video.py"),
  });
}

static QString resolveExportPython()
{
  const QString fromEnv = qEnvironmentVariable("SPECTRUM_PYTHON");
  if (!fromEnv.isEmpty() && QFileInfo::exists(fromEnv))
    return fromEnv;
  const QString rfuavPy = qEnvironmentVariable("RFUAV_PYTHON");
  if (!rfuavPy.isEmpty() && QFileInfo::exists(rfuavPy))
    return rfuavPy;
#ifdef Q_OS_WIN
  const QString hit = firstExistingFile({
      QStringLiteral("C:/Users/admin/AppData/Local/Programs/Python/Python312/python.exe"),
      QStringLiteral("C:/Users/admin/AppData/Local/Programs/Python/Python311/python.exe"),
      QStringLiteral("C:/Python312/python.exe"),
      QStringLiteral("C:/Python311/python.exe"),
  });
  if (!hit.isEmpty())
    return hit;
  return QStringLiteral("python");
#else
  return QStringLiteral("python3");
#endif
}

static QString resolveSpectrumRootForExport()
{
  const QString env = qEnvironmentVariable("SPECTRUM_ROOT");
  if (!env.isEmpty() && QDir(env).exists())
    return QDir::cleanPath(env);
  const QString appDir = QCoreApplication::applicationDirPath();
  const QStringList candidates = {
      QStringLiteral("C:/Users/admin/Desktop/X410/Spectrum"),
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

static QString resolveRfuavRootForExport()
{
  const QString env = qEnvironmentVariable("RFUAV_ROOT");
  if (!env.isEmpty() && QDir(env).exists())
    return QDir::cleanPath(env);
  const QString spectrum = resolveSpectrumRootForExport();
  QStringList candidates;
  if (!spectrum.isEmpty())
    candidates << spectrum + "/RFUAV";
  candidates << QStringLiteral("C:/Users/admin/Desktop/X410/Spectrum/RFUAV");
  candidates << QCoreApplication::applicationDirPath() + "/../../RFUAV";
  candidates << QCoreApplication::applicationDirPath() + "/../../../RFUAV";
  for (const QString &p : candidates) {
    const QDir d(QDir::cleanPath(p));
    if (d.exists(QStringLiteral("run_waterfall_live.py"))
        || d.exists(QStringLiteral("graphic/StreamingWaterfall.py")))
      return d.absolutePath();
  }
  return QString();
}

void MainWindow::onDetectionPresetChanged(int index)
{
  if (index == 0) {
    // Balanced = bridge scroll-profile smooth
    m_wfInferEverySpin->setValue(8);
    m_wfFpsSpin->setValue(11.0);
    m_wfFrameGapSpin->setValue(48);
    m_wfTimeScaleSpin->setValue(384);
  } else if (index == 1) {
    // Fast = bridge scroll-profile demo
    m_wfInferEverySpin->setValue(10);
    m_wfFpsSpin->setValue(12.0);
    m_wfFrameGapSpin->setValue(40);
    m_wfTimeScaleSpin->setValue(320);
  }
}

void MainWindow::onExportDemoVideo()
{
  if (m_exportProc->state() != QProcess::NotRunning) {
    appendLog("Demo export already running.\n");
    return;
  }

  const QString spectrum = resolveSpectrumRootForExport();
  const QString claWeight = !spectrum.isEmpty()
      ? spectrum + QStringLiteral("/weights/weight/exp1/ResNet50.pth")
      : QString();
  const QString cfgYaml = !spectrum.isEmpty()
      ? spectrum + QStringLiteral("/configs/inference_rfuav5.yaml")
      : QString();
  const QString detWeight = !spectrum.isEmpty()
      ? spectrum + QStringLiteral("/weights/weight/RFUAV_stage1.pt")
      : QString();

  if (claWeight.isEmpty() || !QFileInfo::exists(claWeight)) {
    appendLog("Missing Spectrum HF ResNet50.pth — run: python tools/download_rfuav_weights.py\n");
    statusBar()->showMessage("ResNet50 weights missing", 5000);
    return;
  }

  const QString desktop = QStandardPaths::writableLocation(QStandardPaths::DesktopLocation);
  const QString defaultOut = desktop.isEmpty()
      ? (QDir::homePath() + "/Desktop/RFUAV_demo_export.mp4")
      : (desktop + "/RFUAV_demo_export.mp4");
  const QString outPath = QFileDialog::getSaveFileName(
      this, "Export demo video", defaultOut, "MP4 video (*.mp4);;All files (*.*)");
  if (outPath.isEmpty())
    return;

  QStringList args;
  QString iq = m_wfIqEdit->text().trimmed();
  if (iq.isEmpty()) {
    const QStringList iqCands = {
        QStringLiteral("C:/Users/admin/Desktop/X410/IQ_dataset/RFUAV/DJIMINI4PRO/DJI MINI4 PRO/VTSBW=10/pack1_0-1s.iq"),
        QStringLiteral("C:/Users/admin/Desktop/X410/IQ_dataset/RFUAV/DJIMAVIC3PRO/DJI MAVIC3 PRO/VTSBW=10/pack1_0-1s.iq"),
        QStringLiteral("C:/Users/admin/Desktop/X410/IQ_dataset/RFUAV/DJIMINI3/DJI MINI3/VTSBW=10/pack2_0-1s.iq"),
    };
    for (const QString &cand : iqCands) {
      if (QFileInfo::exists(cand)) {
        iq = cand;
        break;
      }
    }
  }

  // v1 look (orange energy+ResNet, no YOLO) + scroll-stable tracking.
  auto appendQualityArgs = [&](QStringList &dst) {
    dst << QStringLiteral("--mode") << QStringLiteral("single")
        << QStringLiteral("--time-scale") << QStringLiteral("8192")
        << QStringLiteral("--frame-gap") << QStringLiteral("128")
        << QStringLiteral("--conf-threshold") << QStringLiteral("8")
        << QStringLiteral("--bbox-percentile") << QStringLiteral("68")
        << QStringLiteral("--snr-min-db") << QStringLiteral("1.2")
        << QStringLiteral("--fps") << QStringLiteral("5")
        << QStringLiteral("--width") << QStringLiteral("1280")
        << QStringLiteral("--height") << QStringLiteral("720")
        << QStringLiteral("--max-frames") << QStringLiteral("150");
  };

#ifdef X410_OFFLINE_SPECTRUM
  const QString exportPy = resolveExportPy();
  if (exportPy.isEmpty()) {
    appendLog("export_demo_video.py not found.\n");
    statusBar()->showMessage("Export script not found", 4000);
    return;
  }
  const QString python = resolveExportPython();
  args << QStringLiteral("-u") << exportPy
       << QStringLiteral("--out") << outPath
       << QStringLiteral("--cla-weight") << QDir::toNativeSeparators(claWeight);
  if (QFileInfo::exists(cfgYaml))
    args << QStringLiteral("--cfg") << QDir::toNativeSeparators(cfgYaml);
  if (QFileInfo::exists(detWeight))
    args << QStringLiteral("--det-weight") << QDir::toNativeSeparators(detWeight);
  if (!iq.isEmpty())
    args << QStringLiteral("--iq") << iq;
  appendQualityArgs(args);

  QProcessEnvironment env = QProcessEnvironment::systemEnvironment();
  const QString rfuav = resolveRfuavRootForExport();
  if (!rfuav.isEmpty())
    env.insert(QStringLiteral("RFUAV_ROOT"), rfuav);
  env.insert(QStringLiteral("SPECTRUM_ROOT"), spectrum);
  env.insert(QStringLiteral("SPECTRUM_CLA_WEIGHT"), claWeight);
  if (QFileInfo::exists(cfgYaml))
    env.insert(QStringLiteral("SPECTRUM_CFG"), cfgYaml);
  if (QFileInfo::exists(detWeight))
    env.insert(QStringLiteral("SPECTRUM_DET_WEIGHT"), detWeight);
  env.insert(QStringLiteral("PYTHONUNBUFFERED"), QStringLiteral("1"));
  env.insert(QStringLiteral("PYTHONNOUSERSITE"), QStringLiteral("1"));
  env.insert(QStringLiteral("CUDA_VISIBLE_DEVICES"), QString());
  m_exportProc->setProcessEnvironment(env);
  m_exportProc->setProgram(python);
  m_exportProc->setWorkingDirectory(rfuav.isEmpty() ? spectrum : rfuav);
  appendLog(QString("Starting demo export (Spectrum HF ResNet50, single/orange-only, ts=8192):\n"
                    "  IQ: %1\n  CLA: %2\n  -> %3\n")
                .arg(iq.isEmpty() ? QStringLiteral("(auto)") : iq, claWeight, outPath));
#else
  const QString script = resolveExportScript();
  if (script.isEmpty()) {
    appendLog("export_demo.sh not found.\n");
    statusBar()->showMessage("Export script not found", 4000);
    return;
  }
  args << script << "--out" << outPath
       << "--cla-weight" << claWeight;
  if (QFileInfo::exists(cfgYaml))
    args << "--cfg" << cfgYaml;
  if (QFileInfo::exists(detWeight))
    args << "--det-weight" << detWeight;
  if (!iq.isEmpty())
    args << "--iq" << iq;
  appendQualityArgs(args);

  QProcessEnvironment env = QProcessEnvironment::systemEnvironment();
  if (!spectrum.isEmpty()) {
    env.insert(QStringLiteral("SPECTRUM_ROOT"), spectrum);
    env.insert(QStringLiteral("SPECTRUM_CLA_WEIGHT"), claWeight);
  }
  m_exportProc->setProcessEnvironment(env);
  m_exportProc->setProgram("/bin/bash");
  appendLog(QString("Starting demo export (Spectrum HF ResNet50) -> %1\n").arg(outPath));
#endif

  m_wfExportBtn->setEnabled(false);
  statusBar()->showMessage("Exporting demo video…");
  m_exportProc->setArguments(args);
  m_exportProc->setProcessChannelMode(QProcess::MergedChannels);
  m_exportProc->start();
}

void MainWindow::onExportDemoOutput()
{
  const QByteArray data = m_exportProc->readAllStandardOutput() + m_exportProc->readAllStandardError();
  if (!data.isEmpty())
    appendLog(QString::fromUtf8(data));
}

void MainWindow::onExportDemoFinished(int exitCode, QProcess::ExitStatus status)
{
  Q_UNUSED(status);
  setWaterfallControls(m_waterfall->isRunning());
  if (exitCode == 0) {
    statusBar()->showMessage("Demo video export finished", 5000);
    appendLog("Demo export finished successfully.\n");
  } else {
    statusBar()->showMessage("Demo video export failed", 5000);
    appendLog(QString("Demo export failed (code %1).\n").arg(exitCode));
  }
}

QString MainWindow::buildDevArgsFromConnectionFields() const
{
  const QString mgmt = m_mgmtIpEdit->text().trimmed();
  const QString ch0 = m_ch0IpEdit->text().trimmed();
  const QString ch1 = m_ch1IpEdit->text().trimmed();
  const QString ch2 = m_ch2IpEdit->text().trimmed();
  const QString ch3 = m_ch3IpEdit->text().trimmed();
  if (mgmt.isEmpty() || mgmt.compare(QStringLiteral("none"), Qt::CaseInsensitive) == 0)
    return QString("type=x4xx,addr=%1,second_addr=%2,third_addr=%3,fourth_addr=%4")
        .arg(ch0, ch1, ch2, ch3);
  return QString("type=x4xx,mgmt_addr=%1,addr=%2,second_addr=%3,third_addr=%4,fourth_addr=%5")
      .arg(mgmt, ch0, ch1, ch2, ch3);
}

void MainWindow::syncDevArgsFromConnectionFields()
{
  m_devArgsEdit->setText(buildDevArgsFromConnectionFields());
  appendLog(QString("dev_args updated: %1\n").arg(m_devArgsEdit->text()));
}

void MainWindow::syncConnectionFieldsFromDevArgs()
{
  const QString text = m_devArgsEdit->text();
  auto pick = [&text](const QString &key, const QString &fallback) {
    const QRegExp re(key + "=([^,]+)");
    return re.indexIn(text) >= 0 ? re.cap(1).trimmed() : fallback;
  };
  m_mgmtIpEdit->setText(pick("mgmt_addr", m_mgmtIpEdit->text()));
  m_ch0IpEdit->setText(pick("addr", m_ch0IpEdit->text()));
  m_ch1IpEdit->setText(pick("second_addr", m_ch1IpEdit->text()));
  m_ch2IpEdit->setText(pick("third_addr", m_ch2IpEdit->text()));
  m_ch3IpEdit->setText(pick("fourth_addr", m_ch3IpEdit->text()));
}

QString MainWindow::currentDevArgs() const
{
    const QString text = m_devArgsEdit->text().trimmed();
    return text.isEmpty() ? X410DeviceService::defaultDevArgs() : text;
}

void MainWindow::runDeviceAction(const QString &action, QLabel *targetLabel)
{
    if (m_deviceBusy) {
        appendLog("Device operation already running.\n");
        return;
    }
    m_deviceBusy = true;
    m_deviceOutputLabel = targetLabel;
    if (targetLabel)
        targetLabel->setText(QString("Running %1…").arg(action));
    if (action == QStringLiteral("verify") && m_verifyStatusLabel) {
        m_verifyStatusLabel->setText(QStringLiteral("Running verify…"));
        m_verifyStatusLabel->setStyleSheet(
            "QLabel{background:#3d3d00;color:#ffe066;font-size:16px;font-weight:700;border-radius:4px;padding:8px;}");
    }

    const QString devArgs = currentDevArgs();
    appendLog(QString("[C++ device] %1  dev_args=%2\n").arg(action, devArgs));

    if (action == QStringLiteral("show-ips")) {
        QMetaObject::invokeMethod(m_deviceWorker, "runShowIps", Qt::QueuedConnection,
                                  Q_ARG(QString, devArgs));
    } else if (action == QStringLiteral("ping")) {
        QMetaObject::invokeMethod(m_deviceWorker, "runPing", Qt::QueuedConnection,
                                  Q_ARG(QString, devArgs));
    } else if (action == QStringLiteral("find")) {
        QMetaObject::invokeMethod(m_deviceWorker, "runFind", Qt::QueuedConnection,
                                  Q_ARG(QString, devArgs));
    } else if (action == QStringLiteral("probe")) {
        QMetaObject::invokeMethod(m_deviceWorker, "runProbe", Qt::QueuedConnection,
                                  Q_ARG(QString, devArgs));
    } else if (action == QStringLiteral("check-network")) {
        QMetaObject::invokeMethod(m_deviceWorker, "runCheckNetwork", Qt::QueuedConnection,
                                  Q_ARG(QString, devArgs));
    } else if (action == QStringLiteral("verify")) {
        QMetaObject::invokeMethod(m_deviceWorker, "runVerify", Qt::QueuedConnection,
                                  Q_ARG(QString, devArgs),
                                  Q_ARG(double, m_verifyFcSpin->value()),
                                  Q_ARG(double, m_verifyGainSpin->value()),
                                  Q_ARG(double, m_verifyFsSpin->value()));
    } else if (action == QStringLiteral("rx-rate")) {
        QMetaObject::invokeMethod(m_deviceWorker, "runRxRate", Qt::QueuedConnection,
                                  Q_ARG(QString, devArgs),
                                  Q_ARG(double, m_verifyFcSpin->value()),
                                  Q_ARG(double, m_verifyGainSpin->value()),
                                  Q_ARG(double, m_verifyFsSpin->value()),
                                  Q_ARG(double, 2.0),
                                  Q_ARG(bool, m_rxRateProbeOnly->isChecked()));
    } else {
        m_deviceBusy = false;
        m_deviceOutputLabel = nullptr;
    }
}

void MainWindow::updateVerifyPanel(const X410DeviceServiceResult &result)
{
    const bool pass = result.rxPass && result.deviceMaxFsHz > 0.0;
    m_verifyStatusLabel->setText(pass ? QStringLiteral("PASS — RX OK") : QStringLiteral("FAIL — check log"));
    m_verifyStatusLabel->setStyleSheet(pass
        ? "QLabel{background:#1b4332;color:#95d5b2;font-size:16px;font-weight:700;border-radius:4px;padding:8px;}"
        : "QLabel{background:#5c1a1a;color:#ffb4a2;font-size:16px;font-weight:700;border-radius:4px;padding:8px;}");
    m_verifyFpgaValue->setText(result.fpgaImage.isEmpty() ? QStringLiteral("—") : result.fpgaImage);
    m_verifyMcrValue->setText(result.masterClockHz > 0.0
        ? QString("%1 MHz").arg(result.masterClockHz / 1e6, 0, 'f', 3) : QStringLiteral("—"));
    m_verifyMaxFsValue->setText(result.deviceMaxFsHz > 0.0
        ? QString("%1 Msps").arg(result.deviceMaxFsHz / 1e6, 0, 'f', 3) : QStringLiteral("—"));
    m_verifyTestFsValue->setText(result.testActualFsHz > 0.0
        ? QString("%1 Msps").arg(result.testActualFsHz / 1e6, 0, 'f', 3) : QStringLiteral("—"));
    m_verifyRxValue->setText(result.rxSamples > 0
        ? QString("%1 samples").arg(result.rxSamples) : QStringLiteral("—"));
    m_verifyPowerValue->setText(result.rxSamples > 0
        ? QString("%1 dBFS").arg(result.rxPowerDb, 0, 'f', 2) : QStringLiteral("—"));
    m_verifyDetailEdit->setPlainText(result.text);
}

void MainWindow::updateRxRatePanel(const X410DeviceServiceResult &result)
{
    QString summary;
    summary += QString("FPGA: %1\n").arg(result.fpgaImage);
    summary += QString("Master clock: %1 MHz\n").arg(result.masterClockHz / 1e6, 0, 'f', 3);
    summary += QString("Device max fs: %1 Msps\n").arg(result.deviceMaxFsHz / 1e6, 0, 'f', 3);
    if (result.hostSustainedMsps > 0.0) {
        summary += QString("Host sustained: %1 Msps\n").arg(result.hostSustainedMsps, 0, 'f', 2);
    }
    summary += "\n" + result.text;
    if (m_rxRateDisplayLabel)
        m_rxRateDisplayLabel->setText(summary);
}

void MainWindow::onDeviceReport(const QString &action, X410DeviceServiceResult result)
{
    m_deviceBusy = false;
    appendLog(result.text + "\n");

    if (action == QStringLiteral("verify")) {
        updateVerifyPanel(result);
    } else if (action == QStringLiteral("rx-rate")) {
        updateRxRatePanel(result);
    } else if (m_deviceOutputLabel) {
        m_deviceOutputLabel->setText(result.text);
    }

    if (result.ok && result.measuredMaxFsHz > 0.0 &&
        (action == QStringLiteral("verify") || action == QStringLiteral("rx-rate"))) {
        const double cap = std::max(300e6, result.measuredMaxFsHz);
        m_wfFsSpin->setRange(1e6, cap);
        m_verifyFsSpin->setRange(1e6, cap);
        m_wfFsSpin->setValue(result.measuredMaxFsHz);
        m_verifyFsSpin->setValue(result.measuredMaxFsHz);
        appendLog(QString("[device] Live sample rate set to %1 Hz (device clock max)\n")
                      .arg(result.measuredMaxFsHz, 0, 'f', 0));
    }

    m_deviceOutputLabel = nullptr;
    statusBar()->showMessage(result.ok ? "Device operation OK" : "Device operation failed", 4000);
}

void MainWindow::onShellToolOutput()
{
    const QByteArray data = m_shellProc->readAllStandardOutput() + m_shellProc->readAllStandardError();
    if (!data.isEmpty()) {
        appendLog(QString::fromUtf8(data));
        if (m_deviceOutputLabel)
            m_deviceOutputLabel->setText(QString::fromUtf8(data).trimmed());
    }
}

void MainWindow::onShellToolFinished(int exitCode, QProcess::ExitStatus status)
{
    Q_UNUSED(status);
    statusBar()->showMessage(exitCode == 0 ? "Shell tool finished" : "Shell tool failed", 4000);
    m_deviceOutputLabel = nullptr;
}

void MainWindow::onPlaceholderAction(const QString &name){
  if(name=="ClearLog"){m_logEdit->clear(); return;}
  if(name=="ShowIPs"){
    runDeviceAction(QStringLiteral("show-ips"), m_connDisplayLabel);
    m_tabs->setCurrentIndex(0);
    return;
  }
  if(name=="PingIPs"){
    syncDevArgsFromConnectionFields();
    runDeviceAction(QStringLiteral("ping"), m_connDisplayLabel);
    m_tabs->setCurrentIndex(0);
    return;
  }
  if(name=="Connect"){
    syncDevArgsFromConnectionFields();
    runDeviceAction(QStringLiteral("check-network"), m_connDisplayLabel);
    m_tabs->setCurrentIndex(0);
    return;
  }
  if(name=="Disconnect"){
    appendLog("Disconnect: stop any running waterfall/Live stream first.\n");
    m_connDisplayLabel->setText("Disconnect is handled by stopping Live waterfall / closing UHD stream.");
    m_tabs->setCurrentIndex(0);
    return;
  }
  if(name=="ConnRefresh"){
    syncConnectionFieldsFromDevArgs();
    runDeviceAction(QStringLiteral("show-ips"), m_connDisplayLabel);
    m_tabs->setCurrentIndex(0);
    return;
  }
  if(name=="FindDevices"){
    syncDevArgsFromConnectionFields();
    runDeviceAction(QStringLiteral("find"), m_connDisplayLabel);
    m_tabs->setCurrentIndex(0);
    return;
  }
  if(name=="NetSetup"){
    m_tabs->setCurrentIndex(5);
    appendLog("Network setup is not included in the Windows Spectrum console "
              "(IQ-file mode, no Live SDR / X410 data-plane scripts).\n");
    return;
  }
  if(name=="VerifyRun"){
    syncDevArgsFromConnectionFields();
    m_wfFcSpin->setValue(m_verifyFcSpin->value());
    m_wfGainSpin->setValue(m_verifyGainSpin->value());
    m_wfFsSpin->setValue(m_verifyFsSpin->value());
    runDeviceAction(QStringLiteral("verify"), nullptr);
    m_tabs->setCurrentIndex(1);
    return;
  }
  if(name=="RxRateRun"){
    syncDevArgsFromConnectionFields();
    runDeviceAction(QStringLiteral("rx-rate"), m_rxRateDisplayLabel);
    m_tabs->setCurrentIndex(2);
    return;
  }
  appendLog(QString("[placeholder] %1").arg(name));
  statusBar()->showMessage("Placeholder: "+name, 3000);
  if(name.startsWith("Spectrum")){m_tabs->setCurrentIndex(3); if(!m_waterfall->isRunning()) m_spectrumDisplayLabel->setText("[placeholder] "+name); return;}
  if(name.startsWith("TxRx")){m_tabs->setCurrentIndex(4); m_txRxDisplayLabel->setText("[placeholder] "+name); return;}
  m_tabs->setCurrentIndex(5); m_toolsDisplayLabel->setText("[placeholder] "+name);
}
