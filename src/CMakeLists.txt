cmake_minimum_required(VERSION 3.20)
# The bundle must load on macOS 15, whatever macOS and SDK built it. Must come before project().
set(CMAKE_OSX_DEPLOYMENT_TARGET "15.0" CACHE STRING "Minimum macOS version")
project(LTXInpaintVideoOFX LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 14)  # OFX 1.4 Support uses throw() specs and auto_ptr
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# build.sh passes -DLTXIV_VERSION=1.00 for cvt1.00. Also the plugin version hosts store.
if(NOT DEFINED LTXIV_VERSION)
  set(LTXIV_VERSION "1.0")
endif()
string(REPLACE "." ";" LTXIV_VERSION_PARTS "${LTXIV_VERSION}")
list(GET LTXIV_VERSION_PARTS 0 LTXIV_VERSION_MAJOR)
list(GET LTXIV_VERSION_PARTS 1 LTXIV_VERSION_MINOR)
# "08" would be an invalid octal literal in C++.
string(REGEX REPLACE "^0+([0-9])" "\\1" LTXIV_VERSION_MINOR "${LTXIV_VERSION_MINOR}")

set(OFX_DIR ${CMAKE_SOURCE_DIR}/third_party/openfx)
set(BUNDLE_NAME LTXInpaintVideo)
set(BUNDLE_DIR ${CMAKE_BINARY_DIR}/${BUNDLE_NAME}.ofx.bundle)
set(PLUGIN_ID com.creativevideotips.ltx.inpaintvideo)

add_library(ofx_support STATIC
  ${OFX_DIR}/Support/Library/ofxsCore.cpp
  ${OFX_DIR}/Support/Library/ofxsImageEffect.cpp
  ${OFX_DIR}/Support/Library/ofxsInteract.cpp
  ${OFX_DIR}/Support/Library/ofxsLog.cpp
  ${OFX_DIR}/Support/Library/ofxsMultiThread.cpp
  ${OFX_DIR}/Support/Library/ofxsParams.cpp
  ${OFX_DIR}/Support/Library/ofxsProperty.cpp
  ${OFX_DIR}/Support/Library/ofxsPropertyValidation.cpp)
target_include_directories(ofx_support PUBLIC ${OFX_DIR}/include ${OFX_DIR}/Support/include)
target_compile_options(ofx_support PRIVATE -w -fvisibility=hidden)

if(NOT APPLE)
  message(FATAL_ERROR "This plugin builds on macOS (Apple Silicon) only")
endif()
enable_language(OBJCXX)

add_library(${BUNDLE_NAME} MODULE
  ofx/src/plugin.cpp
  ofx/src/log.cpp
  ofx/src/user_config.cpp
  ofx/src/platform_macos.cpp
  ofx/src/platform_macos_metal.mm
  ofx/src/transport.cpp
  ofx/src/process.cpp
  ofx/src/marker.cpp
  ofx/src/roi.cpp)
target_link_libraries(${BUNDLE_NAME} PRIVATE ofx_support "-framework Metal" "-framework Foundation"
  pthread)
target_compile_definitions(${BUNDLE_NAME} PRIVATE LTXIV_VERSION="${LTXIV_VERSION}"
  LTXIV_VERSION_MAJOR=${LTXIV_VERSION_MAJOR} LTXIV_VERSION_MINOR=${LTXIV_VERSION_MINOR})
target_compile_options(${BUNDLE_NAME} PRIVATE -Wall -Wextra -Wno-deprecated-declarations -Wno-deprecated
  -fvisibility=hidden)
target_link_options(${BUNDLE_NAME} PRIVATE -Wl,-exported_symbols_list,${OFX_DIR}/Support/include/osxSymbols)
file(WRITE ${BUNDLE_DIR}/Contents/Info.plist
"<?xml version=\"1.0\" encoding=\"UTF-8\"?>
<!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" \"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">
<plist version=\"1.0\">
<dict>
  <key>CFBundleExecutable</key><string>${BUNDLE_NAME}.ofx</string>
  <key>CFBundleIdentifier</key><string>${PLUGIN_ID}</string>
  <key>CFBundleName</key><string>LTX Inpaint Video</string>
  <key>CFBundlePackageType</key><string>BNDL</string>
  <key>CFBundleVersion</key><string>${LTXIV_VERSION}</string>
  <key>CFBundleShortVersionString</key><string>${LTXIV_VERSION}</string>
</dict>
</plist>
")
set_target_properties(${BUNDLE_NAME} PROPERTIES
  PREFIX "" SUFFIX ".ofx"
  LIBRARY_OUTPUT_DIRECTORY ${BUNDLE_DIR}/Contents/MacOS)

# The Python side goes in the bundle's Resources, refreshed on every build.
add_custom_target(bundle_resources ALL
  COMMAND ${CMAKE_COMMAND} -E rm -rf ${BUNDLE_DIR}/Contents/Resources
  COMMAND ${CMAKE_COMMAND} -E make_directory ${BUNDLE_DIR}/Contents/Resources/worker
  COMMAND ${CMAKE_COMMAND} -E copy_directory ${CMAKE_SOURCE_DIR}/worker/ltxag_worker
          ${BUNDLE_DIR}/Contents/Resources/worker/ltxag_worker
  COMMAND ${CMAKE_COMMAND} -E copy_directory ${CMAKE_SOURCE_DIR}/worker/ltxiv_worker
          ${BUNDLE_DIR}/Contents/Resources/worker/ltxiv_worker
  COMMAND ${CMAKE_COMMAND} -E copy ${CMAKE_SOURCE_DIR}/worker/ltx_worker.py
          ${CMAKE_SOURCE_DIR}/worker/inpaint_worker.py ${CMAKE_SOURCE_DIR}/worker/inpaint_job.py
          ${CMAKE_SOURCE_DIR}/worker/inpaint_open_folder.py
          ${CMAKE_SOURCE_DIR}/worker/inpaint_render.py
          ${BUNDLE_DIR}/Contents/Resources/worker/
  COMMAND ${CMAKE_COMMAND} -E copy_directory ${CMAKE_SOURCE_DIR}/helper ${BUNDLE_DIR}/Contents/Resources/helper
  COMMAND ${CMAKE_COMMAND} -E copy ${CMAKE_SOURCE_DIR}/licence.txt ${CMAKE_SOURCE_DIR}/LICENSE
          ${CMAKE_SOURCE_DIR}/NOTICE ${BUNDLE_DIR}/Contents/Resources/
  COMMAND ${CMAKE_COMMAND} -E copy ${CMAKE_SOURCE_DIR}/ofx/resources/${PLUGIN_ID}.png
          ${BUNDLE_DIR}/Contents/Resources/${PLUGIN_ID}.png
  DEPENDS ${BUNDLE_NAME})

enable_testing()
foreach(name job_size roi)
  add_executable(test_${name} ofx/tests/test_${name}.cpp)
  target_include_directories(test_${name} PRIVATE ofx/src)
  add_test(NAME ${name} COMMAND test_${name})
endforeach()
target_sources(test_roi PRIVATE ofx/src/roi.cpp)
add_executable(test_load_bundle ofx/tests/test_load_bundle.cpp)
target_include_directories(test_load_bundle PRIVATE ${OFX_DIR}/include)
target_link_libraries(test_load_bundle PRIVATE dl)
add_dependencies(test_load_bundle ${BUNDLE_NAME})
add_test(NAME load_bundle COMMAND test_load_bundle ${BUNDLE_DIR}/Contents/MacOS/${BUNDLE_NAME}.ofx)

# The bundle in a small host, with a throwaway home folder. --process (by hand) also runs the model.
add_executable(test_node ofx/tests/test_node.cpp ofx/tests/host/ofx_host.cpp)
target_include_directories(test_node PRIVATE ofx/tests ofx/tests/host ${OFX_DIR}/include)
target_link_libraries(test_node PRIVATE dl)
add_dependencies(test_node ${BUNDLE_NAME} bundle_resources)
add_test(NAME node COMMAND test_node ${BUNDLE_DIR}/Contents/MacOS/${BUNDLE_NAME}.ofx)
