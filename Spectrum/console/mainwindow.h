#ifndef MAINWINDOW_H
#define MAINWINDOW_H
#include <QMainWindow>
#include <QTabWidget>
#include <QLineEdit>
#include <QPlainTextEdit>
#include <QLabel>
#include <QComboBox>
#include <QCheckBox>
#include <QPushButton>
#include <QDoubleSpinBox>
#include <QSpinBox>
#include <QProcess>
#include <QRadioButton>
#include <QButtonGroup>
#include <QSize>
#include <QPixmap>
#include <QJsonObject>
#include <QThread>

#include "x410_device_service.h"

class WaterfallWorker;
class DetectSnapPreviewDialog;
class X410DeviceWorker;

struct DetectSnapshotItem {
    QPixmap pixmap;
    QString label;
    double prob = 0.0;
    int trackId = 0;
};

class MainWindow : public QMainWindow {
    Q_OBJECT
public:
    explicit MainWindow(QWidget *parent = nullptr);
    ~MainWindow() override;
private slots:
    void onPlaceholderAction(const QString &name);
    void onDeviceReport(const QString &action, X410DeviceServiceResult result);
    void onShellToolOutput();
    void onShellToolFinished(int exitCode, QProcess::ExitStatus status);
    void onWaterfallStart();
    void onWaterfallPause();
    void onWaterfallStop();
    void onWaterfallSnapshot();
    void onWaterfallBrowseIq();
    void onWaterfallFrame(const QPixmap &pixmap, const QJsonObject &frameMeta);
    void onWaterfallDetect(const QString &json);
    void onDetectSpectrogram(const QString &json);
    void onDetectSnapPrev();
    void onDetectSnapNext();
    void onDetectSnapExpand();
    void onWaterfallLog(const QString &text);
    void onWaterfallFinished(bool ok);
    void onWaterfallSnapshotSaved(const QString &path);
    void onExportDemoVideo();
    void onExportDemoFinished(int exitCode, QProcess::ExitStatus status);
    void onExportDemoOutput();
    void onDetectionPresetChanged(int index);
    void onSourceChanged();
private:
    void setupUi();
    QWidget *makeConnectionTab();
    QWidget *makeVerifyTab();
    QWidget *makeRxRateTab();
    QWidget *makeSpectrumTab();
    QWidget *makeTxRxTab();
    QWidget *makeToolsTab();
    void appendLog(const QString &text);
    void setWaterfallControls(bool running);
    void clearDetectSnapshots();
    void appendDetectSnapshot(const QPixmap &pixmap, const QString &label, double prob, int trackId);
    void updateDetectSnapView();
    QString buildDevArgsFromConnectionFields() const;
    void syncDevArgsFromConnectionFields();
    void syncConnectionFieldsFromDevArgs();
    void runDeviceAction(const QString &action, QLabel *targetLabel);
    void updateVerifyPanel(const X410DeviceServiceResult &result);
    void updateRxRatePanel(const X410DeviceServiceResult &result);
    QString currentDevArgs() const;

    QLineEdit *m_devArgsEdit;
    QPlainTextEdit *m_logEdit;
    QTabWidget *m_tabs;
    QLabel *m_connDisplayLabel;
    QLabel *m_verifyStatusLabel;
    QLabel *m_verifyFpgaValue;
    QLabel *m_verifyMcrValue;
    QLabel *m_verifyMaxFsValue;
    QLabel *m_verifyTestFsValue;
    QLabel *m_verifyRxValue;
    QLabel *m_verifyPowerValue;
    QPlainTextEdit *m_verifyDetailEdit;
    QLabel *m_rxRateDisplayLabel;
    QLabel *m_spectrumDisplayLabel;
    QLabel *m_detectLabel;
    QLabel *m_detectSnapLabel;
    QLabel *m_detectSnapCaption;
    QLabel *m_detectSnapIndexLabel;
    QLabel *m_txRxDisplayLabel;
    QLabel *m_toolsDisplayLabel;
    QLineEdit *m_mgmtIpEdit;
    QLineEdit *m_ch0IpEdit;
    QLineEdit *m_ch1IpEdit;
    QLineEdit *m_ch2IpEdit;
    QLineEdit *m_ch3IpEdit;
    QDoubleSpinBox *m_verifyFcSpin;
    QDoubleSpinBox *m_verifyGainSpin;
    QDoubleSpinBox *m_verifyFsSpin;
    QCheckBox *m_rxRateProbeOnly;
    QLineEdit *m_wfIqEdit;
    QComboBox *m_wfModeCombo;
    QCheckBox *m_wfDetectCheck;
    QCheckBox *m_wfLoopCheck;
    QRadioButton *m_wfSourceFile;
    QRadioButton *m_wfSourceLive;
    QDoubleSpinBox *m_wfFpsSpin;
    QDoubleSpinBox *m_wfConfSpin;
    QSpinBox *m_wfFrameGapSpin;
    QSpinBox *m_wfTimeScaleSpin;
    QSpinBox *m_wfInferEverySpin;
    QDoubleSpinBox *m_wfFcSpin;
    QDoubleSpinBox *m_wfGainSpin;
    QDoubleSpinBox *m_wfFsSpin;
    QComboBox *m_wfPresetCombo;
    QPushButton *m_wfStartBtn;
    QPushButton *m_wfPauseBtn;
    QPushButton *m_wfStopBtn;
    QPushButton *m_wfSnapBtn;
    QPushButton *m_wfExportBtn;
    QPushButton *m_detectSnapPrevBtn;
    QPushButton *m_detectSnapNextBtn;
    QPushButton *m_detectSnapExpandBtn;
    DetectSnapPreviewDialog *m_detectSnapPreview;
    WaterfallWorker *m_waterfall;
    QProcess *m_exportProc;
    QProcess *m_shellProc;
    X410DeviceWorker *m_deviceWorker;
    QThread *m_deviceThread;
    QLabel *m_deviceOutputLabel;
    bool m_deviceBusy;
    bool m_waterfallPaused;
    QSize m_spectrumPixmapSize;
    QSize m_lastFrameSize;
    QPixmap m_scaledSpectrumPixmap;
    QVector<DetectSnapshotItem> m_detectSnapshots;
    int m_detectSnapIndex;
};
#endif
