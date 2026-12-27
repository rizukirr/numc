# Helper macro: add a test executable and register it with ctest
macro(numc_test name src)
    add_executable(${name} ${src})
    target_link_libraries(${name} PRIVATE numc::numc)
    target_include_directories(${name} PRIVATE ${PROJECT_SOURCE_DIR}/src)
    add_test(NAME ${name} COMMAND ${name})
    if(NUMC_ENABLE_ASAN AND EXISTS "${PROJECT_SOURCE_DIR}/tests/lsan_suppressions.txt")
        set_tests_properties(${name} PROPERTIES ENVIRONMENT
            "LSAN_OPTIONS=suppressions=${PROJECT_SOURCE_DIR}/tests/lsan_suppressions.txt")
    endif()
endmacro()

# -- core --------------------------------------------------------------------
numc_test(test_arena            core/test_arena.c)
numc_test(test_ctx              core/test_ctx.c)
numc_test(test_checkpoint       core/test_checkpoint.c)
numc_test(test_create           core/test_create.c)
numc_test(test_properties       core/test_properties.c)
numc_test(test_zeros            core/test_zeros.c)
numc_test(test_fill             core/test_fill.c)
numc_test(test_write            core/test_write.c)
numc_test(test_copy             core/test_copy.c)
numc_test(test_contiguous       core/test_contiguous.c)
numc_test(test_copy_speed       core/test_copy_speed.c)
numc_test(test_reshape          core/test_reshape.c)
numc_test(test_concat           core/test_concat.c)
numc_test(test_stack            core/test_stack.c)
numc_test(test_transpose        core/test_transpose.c)
numc_test(test_slice            core/test_slice.c)
numc_test(test_print            core/test_print.c)
numc_test(test_error            core/test_error.c)
numc_test(test_one_hot          core/test_one_hot.c)

# -- elemwise -----------------------------------------------------------------
numc_test(test_add              elemwise/test_add.c)
numc_test(test_sub              elemwise/test_sub.c)
numc_test(test_mul              elemwise/test_mul.c)
numc_test(test_div              elemwise/test_div.c)
numc_test(test_scalar           elemwise/test_scalar.c)
numc_test(test_neg              elemwise/test_neg.c)
numc_test(test_abs              elemwise/test_abs.c)
numc_test(test_log              elemwise/test_log.c)
numc_test(test_exp              elemwise/test_exp.c)
numc_test(test_sqrt             elemwise/test_sqrt.c)
numc_test(test_pow              elemwise/test_pow.c)
numc_test(test_clip             elemwise/test_clip.c)
numc_test(test_broadcast        elemwise/test_broadcast.c)
numc_test(test_comparison       elemwise/test_comparison.c)
numc_test(test_where            elemwise/test_where.c)
numc_test(test_fma              elemwise/test_fma.c)
numc_test(test_tanh             elemwise/test_tanh.c)
numc_test(test_sigmoid          elemwise/test_sigmoid.c)
numc_test(test_threads          elemwise/test_threads.c)

# -- reduction ----------------------------------------------------------------
numc_test(test_sum              reduction/test_sum.c)
numc_test(test_mean             reduction/test_mean.c)
numc_test(test_max              reduction/test_max.c)
numc_test(test_min              reduction/test_min.c)
numc_test(test_argmax           reduction/test_argmax.c)
numc_test(test_argmin           reduction/test_argmin.c)
numc_test(test_dot              reduction/test_dot.c)
numc_test(test_dot_nd           reduction/test_dot_nd.c)
numc_test(test_axis_middle      reduction/test_axis_middle.c)
# Under QEMU the time it measures is the time of the emulator.
if(NOT CMAKE_CROSSCOMPILING)
    numc_test(test_axis_speed   reduction/test_axis_speed.c)
endif()

# -- matmul ----------------------------------------------------------------
numc_test(test_matmul_naive     matmul/test_matmul_naive.c)
numc_test(test_matmul           matmul/test_matmul.c)
if(NOT WIN32)
    target_link_libraries(test_matmul PRIVATE m)
endif()
# Replaces aligned_alloc, which Windows and a shared numc on macOS do not allow.
if(NOT WIN32 AND NOT (APPLE AND BUILD_SHARED_LIBS))
    numc_test(test_matmul_oom   matmul/test_matmul_oom.c)
    numc_test(test_reduce_views reduction/test_reduce_views.c)
    target_link_libraries(test_reduce_views PRIVATE m)
endif()

# -- random ----------------------------------------------------------------
numc_test(test_rand             random/test_rand.c)
numc_test(test_randn            random/test_randn.c)
numc_test(test_random_init      random/test_random_init.c)
numc_test(test_random_he        random/test_random_he.c)
numc_test(test_random_xavier    random/test_random_xavier.c)

# -- intrinsics ----------------------------------------------------------------
# Only for toolchains that ask for SVE. numc's own options follow the toolchain
# flags, so the test stops compiling if they turn SVE off.
if(CMAKE_C_FLAGS MATCHES "\\+sve|armv9")
    numc_test(test_sve          intrinsics/test_sve.c)
    target_compile_options(test_sve PRIVATE
        $<TARGET_PROPERTY:numc,COMPILE_OPTIONS>)
endif()
