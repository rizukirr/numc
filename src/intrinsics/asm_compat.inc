/*
 * Lets the x86-64 kernels build on ELF and Windows. Kernel bodies use the SysV
 * argument registers. On Windows, macros at entry and exit move the arguments and
 * save the extra registers.
 *
 *            SysV (Linux, macOS)              Win64
 * arguments  rdi rsi rdx rcx r8 r9 [rsp+8]    rcx rdx r8 r9 [rsp+40] [+48] [+56]
 * preserved  rbx rbp r12-r15                  also rdi rsi xmm6-xmm15
 */

/* ELF needs symbol types and sizes, COFF does not. */

#if defined(_WIN32) || defined(_WIN64)
#define DECLARE_FUNC(name)
#define END_FUNC(name)
#define GNU_STACK_NOTE
#else
#define DECLARE_FUNC(name) .type name, @function
#define END_FUNC(name)     .size name, .-name
/* Non-executable stack. Goes at the end of each .S file. */
#define GNU_STACK_NOTE     .section .note.GNU-stack,"",@progbits
#endif

/* Save what Win64 preserves: 2 pushes (16 bytes) + 10 xmm registers (160 bytes)
 * = 176 bytes. */

#if defined(_WIN32) || defined(_WIN64)

.macro WIN64_SAVE
    push    %rdi
    push    %rsi
    sub     $160, %rsp
    vmovdqu %xmm6,  0(%rsp)
    vmovdqu %xmm7,  16(%rsp)
    vmovdqu %xmm8,  32(%rsp)
    vmovdqu %xmm9,  48(%rsp)
    vmovdqu %xmm10, 64(%rsp)
    vmovdqu %xmm11, 80(%rsp)
    vmovdqu %xmm12, 96(%rsp)
    vmovdqu %xmm13, 112(%rsp)
    vmovdqu %xmm14, 128(%rsp)
    vmovdqu %xmm15, 144(%rsp)
.endm

.macro WIN64_RESTORE
    vmovdqu 0(%rsp),   %xmm6
    vmovdqu 16(%rsp),  %xmm7
    vmovdqu 32(%rsp),  %xmm8
    vmovdqu 48(%rsp),  %xmm9
    vmovdqu 64(%rsp),  %xmm10
    vmovdqu 80(%rsp),  %xmm11
    vmovdqu 96(%rsp),  %xmm12
    vmovdqu 112(%rsp), %xmm13
    vmovdqu 128(%rsp), %xmm14
    vmovdqu 144(%rsp), %xmm15
    add     $160, %rsp
    pop     %rsi
    pop     %rdi
.endm

/* Move 6 arguments from Win64 to SysV places, right after WIN64_SAVE. Arguments 5
 * and 6 were at rsp+40 and rsp+48, now 176 bytes further: 216 and 224. The order
 * of the moves never overwrites an argument that is still needed. */
.macro WIN64_REMAP_ARGS6
    mov     %rcx, %rdi
    mov     %rdx, %rsi
    mov     %r8,  %rdx
    mov     %r9,  %rcx
    mov     216(%rsp), %r8
    mov     224(%rsp), %r9
.endm

/* Stack offset of argument 7 after WIN64_SAVE and 6 pushes (48 bytes).
 * Win64: 56 + 176 + 48 = 280. SysV: 8 + 48 = 56. */
#define LOOP_ARG7_OFF 280

#else /* SysV — macros expand to nothing */

.macro WIN64_SAVE
.endm

.macro WIN64_RESTORE
.endm

.macro WIN64_REMAP_ARGS6
.endm

#define LOOP_ARG7_OFF 56

#endif /* _WIN32 || _WIN64 */
