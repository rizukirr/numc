cmake_minimum_required(VERSION 3.25)
if(POLICY CMP0194)
    cmake_policy(SET CMP0194 NEW)
endif()
project(numc VERSION 0.1.1 LANGUAGES C ASM)
set(NUMC_VERSION_SUFFIX "-rc.1")
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

if(CMAKE_C_COMPILER_ID STREQUAL "MSVC")
    message(FATAL_ERROR
        "cl.exe lacks C23 features that numc needs, such as constexpr. "
        "Build numc with clang-cl: -G Ninja -DCMAKE_C_COMPILER=clang-cl. "
        "Projects built with cl.exe can link the result.")
endif()

# Target standard
set(CMAKE_C_STANDARD 23)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Output directories
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)

# Standalone detection: are we the top-level project?
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    set(NUMC_STANDALONE ON)
else()
    set(NUMC_STANDALONE OFF)
endif()

# Options
option(NUMC_BUILD_TESTS      "Build numc tests"             ${NUMC_STANDALONE})
option(NUMC_BUILD_BENCHMARKS "Build numc benchmarks"        ${NUMC_STANDALONE})

option(NUMC_ENABLE_ASAN      "Enable AddressSanitizer"      OFF)
option(NUMC_WERROR           "Treat warnings as errors"     OFF)
option(NUMC_OPTIMIZE_NATIVE  "Enable -march=native"         ON)

# Dependencies
find_package(OpenMP)

# clang-cl uses LLVM's OpenMP runtime. A cl.exe project would find Microsoft's
# instead, so numc links the LLVM library by path there.
set(NUMC_USE_OPENMP_TARGET OFF)
if(OpenMP_C_FOUND AND NOT CMAKE_C_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
    set(NUMC_USE_OPENMP_TARGET ON)
endif()

# Generate version header from template
configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/include/numc/version.h.in"
    "${CMAKE_CURRENT_BINARY_DIR}/include/numc/version.h"
    @ONLY
)

# Library (always built)
add_subdirectory(src)


if(NUMC_BUILD_BENCHMARKS)
    add_subdirectory(bench)
endif()

if(NUMC_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

# Install & export (standalone only)
if(NUMC_STANDALONE)
    include(GNUInstallDirs)
    include(CMakePackageConfigHelpers)

    # Install the library target
    install(TARGETS numc
        EXPORT numcTargets
        ARCHIVE  DESTINATION ${CMAKE_INSTALL_LIBDIR}
        LIBRARY  DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME  DESTINATION ${CMAKE_INSTALL_BINDIR}
    )

    # Install public headers
    install(DIRECTORY include/numc
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
        PATTERN "*.in" EXCLUDE
    )

    # Install generated version header
    install(FILES "${CMAKE_CURRENT_BINARY_DIR}/include/numc/version.h"
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/numc
    )

    # Install export set
    install(EXPORT numcTargets
        FILE        numcTargets.cmake
        NAMESPACE   numc::
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/numc
    )

    # Version file
    write_basic_package_version_file(
        "${CMAKE_CURRENT_BINARY_DIR}/numcConfigVersion.cmake"
        COMPATIBILITY SameMajorVersion
    )

    # Config file from template
    configure_package_config_file(
        "${CMAKE_CURRENT_SOURCE_DIR}/cmake/numcConfig.cmake.in"
        "${CMAKE_CURRENT_BINARY_DIR}/numcConfig.cmake"
        INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/numc
    )

    install(FILES
        "${CMAKE_CURRENT_BINARY_DIR}/numcConfig.cmake"
        "${CMAKE_CURRENT_BINARY_DIR}/numcConfigVersion.cmake"
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/numc
    )

    # pkg-config
    configure_file(
        "${CMAKE_CURRENT_SOURCE_DIR}/cmake/numc.pc.in"
        "${CMAKE_CURRENT_BINARY_DIR}/numc.pc"
        @ONLY
    )
    install(FILES "${CMAKE_CURRENT_BINARY_DIR}/numc.pc"
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/pkgconfig
    )
endif()
