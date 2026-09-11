cmake_minimum_required(VERSION 3.16)
project(x410_console VERSION 0.4.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_AUTOMOC ON)

# Windows offline Spectrum console: no UHD / no Live SDR hardware.
option(X410_OFFLINE_SPECTRUM
       "Build Spectrum IQ-file console without UHD (default ON for Windows)"
       OFF)
if(WIN32)
  set(X410_OFFLINE_SPECTRUM ON CACHE BOOL "Offline Spectrum on Windows" FORCE)
endif()

find_package(Qt5 REQUIRED COMPONENTS Widgets Network)

# Sources live directly under Spectrum/console/.
set(X410_SOURCES
    main.cpp
    mainwindow.cpp
    mainwindow.h
    waterfall_worker.cpp
    waterfall_worker.h
    x410_device_worker.cpp
    x410_device_worker.h
    x410_device_service.h
)

if(X410_OFFLINE_SPECTRUM)
  list(APPEND X410_SOURCES x410_device_service_offline.cpp)
  message(STATUS "X410_OFFLINE_SPECTRUM=ON — UHD disabled; Spectrum IQ-file mode")
else()
  find_package(PkgConfig REQUIRED)
  pkg_check_modules(UHD REQUIRED uhd)
  list(APPEND X410_SOURCES x410_device_service.cpp)
endif()

add_executable(x410_console ${X410_SOURCES})

target_link_libraries(x410_console PRIVATE Qt5::Widgets Qt5::Network)

if(X410_OFFLINE_SPECTRUM)
  target_compile_definitions(x410_console PRIVATE X410_OFFLINE_SPECTRUM=1)
else()
  target_include_directories(x410_console PRIVATE ${UHD_INCLUDE_DIRS})
  target_link_libraries(x410_console PRIVATE ${UHD_LIBRARIES})
  target_compile_options(x410_console PRIVATE ${UHD_CFLAGS_OTHER})
endif()

if(MSVC)
  target_compile_options(x410_console PRIVATE /utf-8 /W3)
endif()

install(TARGETS x410_console RUNTIME DESTINATION bin)
