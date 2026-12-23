# Uses an installed numc from a project built with cl.exe.
cmake_minimum_required(VERSION 3.25)
project(numc_msvc_consumer LANGUAGES C)
find_package(numc REQUIRED)

add_executable(consumer_default main.c)
add_executable(consumer_latest main.c)
target_compile_options(consumer_latest PRIVATE /std:clatest)

enable_testing()
foreach(name consumer_default consumer_latest)
    target_link_libraries(${name} PRIVATE numc::numc)
    add_test(NAME ${name} COMMAND ${name})
endforeach()
