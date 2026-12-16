cmake_minimum_required(VERSION 3.22.1)
project(jarvis)

add_library(jarvis SHARED IMPORTED)
set_target_properties(jarvis PROPERTIES
    IMPORTED_LOCATION
    ${CMAKE_SOURCE_DIR}/../../../../jniLibs/${ANDROID_ABI}/libjarvis.so)

add_library(jarvis-jni SHARED jni_bridge.cpp)
target_link_libraries(jarvis-jni jarvis log)
