#include "mainwindow.h"
#include "x410_device_service.h"
#include <QApplication>
#include <QMetaType>

Q_DECLARE_METATYPE(X410DeviceServiceResult)

int main(int argc, char *argv[])
{
    QApplication app(argc, argv);
    qRegisterMetaType<X410DeviceServiceResult>("X410DeviceServiceResult");
    app.setApplicationName("X410 Console");
    app.setStyle("Fusion");
    MainWindow w;
    w.show();
    return app.exec();
}