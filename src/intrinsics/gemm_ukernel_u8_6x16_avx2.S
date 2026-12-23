/*
 * u8 6x16 kernel for packed matmul, AVX2.
 *
 * void numc_gemm_ukernel_u8_6x16_avx2(
 *     const uint8_t *a,  // rdi: packed A
 *     const uint8_t *b,  // rsi: packed B
 *     uint8_t *c,        // rdx: first row of the output tile
 *     uint64_t kc,       // rcx: number of steps
 *     int64_t rso,       // r8:  row stride of c, in elements
 *     int first          // r9d: 1 starts from zero, 0 adds to c
 * );
 *
 * Values are widened to 32 bits. Stores keep the low 8 bits.
 *
 *   ymm0-ymm11   accumulators, 2 per row
 *   ymm12, ymm13 current B row
 *   ymm14        broadcast A value
 *   ymm15        product, since integers have no fused multiply-add
 *
 * The B pointer is moved forward by 128, so that offsets fit in one
 * signed byte and the loop stays small. 4 steps share one pointer update.
 *
 * Prefetch distances, which are empirical:
 *   A: 64 bytes ahead, about 10 steps of 6 bytes
 *   B: 256 bytes ahead, 16 steps of 16 bytes
 */

#if defined(__x86_64__) || defined(_M_X64)
#include "asm_compat.inc"

    .text
    .balign 32
    .globl numc_gemm_ukernel_u8_6x16_avx2
    DECLARE_FUNC(numc_gemm_ukernel_u8_6x16_avx2)

numc_gemm_ukernel_u8_6x16_avx2:
    WIN64_SAVE
    WIN64_REMAP_ARGS6
    /* --- prologue: save callee-saved registers --- */
    push    %rbx
    push    %rbp
    push    %r12
    push    %r13

    mov     %rdx, %rbx          /* rbx = c (free up rdx)                      */
    lea     (%rbx, %r8, 1), %r10 /* r10 = c + 1*rso (rso in bytes for u8)    */
    lea     (%r10, %r8, 1), %r11 /* r11 = c + 2*rso                          */
    lea     (%r11, %r8, 1), %r12 /* r12 = c + 3*rso                          */
    lea     (%r12, %r8, 1), %r13 /* r13 = c + 4*rso                          */
    lea     (%r13, %r8, 1), %rbp /* rbp = c + 5*rso                          */

    /* --- Bias B pointer by +128 --- */
    add     $128, %rsi

    /* --- C prefetch (bring output tile into L1 before compute) --- */
    prefetcht0  (%rbx)
    prefetcht0  (%r10)
    prefetcht0  (%r11)
    prefetcht0  (%r12)
    prefetcht0  (%r13)
    prefetcht0  (%rbp)

    /* --- beta handling: zero accumulators or load existing C --- */
    test    %r9d, %r9d
    jz      .Lu8_load_c

    /* first=1 (beta=0): zero all 12 accumulators */
    vpxor   %ymm0,  %ymm0,  %ymm0
    vpxor   %ymm1,  %ymm1,  %ymm1
    vpxor   %ymm2,  %ymm2,  %ymm2
    vpxor   %ymm3,  %ymm3,  %ymm3
    vpxor   %ymm4,  %ymm4,  %ymm4
    vpxor   %ymm5,  %ymm5,  %ymm5
    vpxor   %ymm6,  %ymm6,  %ymm6
    vpxor   %ymm7,  %ymm7,  %ymm7
    vpxor   %ymm8,  %ymm8,  %ymm8
    vpxor   %ymm9,  %ymm9,  %ymm9
    vpxor   %ymm10, %ymm10, %ymm10
    vpxor   %ymm11, %ymm11, %ymm11
    jmp     .Lu8_preload_b

.Lu8_load_c:
    /* first=0 (beta=1): load existing u8 C, zero-extend to u32 accumulators */
    vpmovzxbd   (%rbx),      %ymm0      /* C[row0, 0:7]  u8->u32  */
    vpmovzxbd   8(%rbx),     %ymm1      /* C[row0, 8:15] u8->u32  */
    vpmovzxbd   (%r10),      %ymm2      /* C[row1, 0:7]            */
    vpmovzxbd   8(%r10),     %ymm3      /* C[row1, 8:15]           */
    vpmovzxbd   (%r11),      %ymm4      /* C[row2, 0:7]            */
    vpmovzxbd   8(%r11),     %ymm5      /* C[row2, 8:15]           */
    vpmovzxbd   (%r12),      %ymm6      /* C[row3, 0:7]            */
    vpmovzxbd   8(%r12),     %ymm7      /* C[row3, 8:15]           */
    vpmovzxbd   (%r13),      %ymm8      /* C[row4, 0:7]            */
    vpmovzxbd   8(%r13),     %ymm9      /* C[row4, 8:15]           */
    vpmovzxbd   (%rbp),      %ymm10     /* C[row5, 0:7]            */
    vpmovzxbd   8(%rbp),     %ymm11     /* C[row5, 8:15]           */

.Lu8_preload_b:
    /* --- Pre-load first B vectors (zero-extend u8 -> u32) --- */
    vpmovzxbd   -128(%rsi),  %ymm12     /* B[0:7]  u8->u32  */
    vpmovzxbd   -120(%rsi),  %ymm13     /* B[8:15] u8->u32  */

    /* --- Main K-loop: 4x unrolled --- */
    mov     %rcx, %rdx              /* rdx = kc (rcx freed for other use)   */
    shr     $2, %rdx                /* rdx = kc / 4 = k_iter               */
    jz      .Lu8_k_left

    .p2align 5
.Lu8_k_loop:

    /* K-iteration 0 */
    prefetcht0 64(%rdi)

    movzbl      0(%rdi), %eax
    vmovd       %eax, %xmm14
    vpbroadcastd %xmm14, %ymm14
    vpmulld     %ymm14, %ymm12, %ymm15
    vpaddd      %ymm15, %ymm0, %ymm0
    vpmulld     %ymm14, %ymm13, %ymm15
    vpaddd      %ymm15, %ymm1, %ymm1

    movzbl      1(%rdi), %eax
    vmovd       %eax, %xmm14
    vpbroadcastd %xmm14, %ymm14
    vpmulld     %ymm14, %ymm12, %ymm15
    vpaddd      %ymm15, %ymm2, %ymm2
    vpmulld     %ymm14, %ymm13, %ymm15
    vpaddd      %ymm15, %ymm3, %ymm3

    movzbl      2(%rdi), %eax
    vmovd       %eax, %xmm14
    vpbroadcastd %xmm14, %ymm14
    vpmulld     %ymm14, %ymm12, %ymm15
    vpaddd      %ymm15, %ymm4, %ymm4
    vpmulld     %ymm14, %ymm13, %ymm15
    vpaddd      %ymm15, %ymm5, %ymm5

    movzbl      3(%rdi), %eax
    vmovd       %eax, %xmm14
    vpbroadcastd %xmm14, %ymm14
    vpmulld     %ymm14, %ymm12, %ymm15
    vpaddd      %ymm15, %ymm6, %ymm6
    vpmulld     %ymm14, %ymm13, %ymm15
    vpaddd      %ymm15, %ymm7, %ymm7

    movzbl      4(%rdi), %eax
    vmovd       %eax, %xmm14
    vpbroadcastd %xmm14, %ymm14
    vpmulld     %ymm14, %ymm12, %ymm15
    vpaddd      %ymm15, %ymm8, %ymm8
    vpmulld     %ymm14, %ymm13, %ymm15
    vpaddd      %ymm15, %ymm9, %ymm9

    movzbl      5(%rdi), %eax
    vmovd       %eax, %xmm14
    vpbroadcastd %xmm14, %ymm14
    vpmulld     %ymm14, %ymm12, %ymm15
    vpaddd      %ymm15, %ymm10, %ymm10
    vpmulld     %ymm14, %ymm13, %ymm15
    vpaddd      %ymm15, %ymm11, %ymm11

    vpmovzxbd   -112(%rsi), %ymm12  /* reload B for K-iter 1 */
    vpmovzxbd   -104(%rsi), %ymm13

    /* K-iteration 1 */
    movzbl      6(%rdi), %eax
    vmovd       %eax, %xmm14
    vpbroadcastd %xmm14, %ymm14
    vpmulld     %ymm14, %ymm12, %ymm15
    vpaddd      %ymm15, %ymm0, %ymm0
    vpmulld     %ymm14, %ymm13, %ymm15
    vpaddd      %ymm15, %ymm1, %ymm1

    movzbl      7(%rdi), %eax
    vmovd       %eax, %xmm14
    vpbroadcastd %xmm14, %ymm14
    vpmulld     %ymm14, %ymm12, %ymm15
    vpaddd      %ymm15, %ymm2, %ymm2
    vpmulld     %ymm14, %ymm13, %ymm15
    vpaddd      %ymm15, %ymm3, %ymm3

    movzbl      8(%rdi), %eax
    vmovd       %eax, %xmm14
    vpbroadcastd %xmm14, %ymm14
    vpmulld     %ymm14, %ymm12, %ymm15
    vpaddd      %ymm15, %ymm4, %ymm4
    vpmulld     %ymm14, %ymm13, %ymm15
    vpaddd      %ymm15, %ymm5, %ymm5

    movzbl      9(%rdi), %eax
    vmovd       %eax, %xmm14
    vpbroadcastd %xmm14, %ymm14
    vpmulld     %ymm14, %ymm12, %ymm15
    vpaddd      %ymm15, %ymm6, %ymm6
    vpmulld     %ymm14, %ymm13, %ymm15
    vpaddd      %ymm15, %ymm7, %ymm7

    movzbl      10(%rdi), %eax
    vmovd       %eax, %xmm14
    vpbroadcastd %xmm14, %ymm14
    vpmulld     %ymm14, %ymm12, %ymm15
    vpaddd      %ymm15, %ymm8, %ymm8
    vpmulld     %ymm14, %ymm13, %ymm15
    vpaddd      %ymm15, %ymm9, %ymm9

    movzbl      11(%rdi), %eax
    vmovd       %eax, %xmm14
    vpbroadcastd %xmm14, %ymm14
    vpmulld     %ymm14, %ymm12, %ymm15
    vpaddd      %ymm15, %ymm10, %ymm10
    vpmulld     %ymm14, %ymm13, %ymm15
    vpaddd      %ymm15, %ymm11, %ymm11

    vpmovzxbd   -96(%rsi),  %ymm12  /* reload B for K-iter 2 */
    vpmovzxbd   -88(%rsi),  %ymm13

    /* K-iteration 2 */
    prefetcht0 88(%rdi)

    movzbl      12(%rdi), %eax
    vmovd       %eax, %xmm14
    vpbroadcastd %xmm14, %ymm14
    vpmulld     %ymm14, %ymm12, %ymm15
    vpaddd      %ymm15, %ymm0, %ymm0
    vpmulld     %ymm14, %ymm13, %ymm15
    vpaddd      %ymm15, %ymm1, %ymm1

    movzbl      13(%rdi), %eax
    vmovd       %eax, %xmm14
    vpbroadcastd %xmm14, %ymm14
    vpmulld     %ymm14, %ymm12, %ymm15
    vpaddd      %ymm15, %ymm2, %ymm2
    vpmulld     %ymm14, %ymm13, %ymm15
    vpaddd      %ymm15, %ymm3, %ymm3

    movzbl      14(%rdi), %eax
    vmovd       %eax, %xmm14
    vpbroadcastd %xmm14, %ymm14
    vpmulld     %ymm14, %ymm12, %ymm15
    vpaddd      %ymm15, %ymm4, %ymm4
    vpmulld     %ymm14, %ymm13, %ymm15
    vpaddd      %ymm15, %ymm5, %ymm5

    movzbl      15(%rdi), %eax
    vmovd       %eax, %xmm14
    vpbroadcastd %xmm14, %ymm14
    vpmulld     %ymm14, %ymm12, %ymm15
    vpaddd      %ymm15, %ymm6, %ymm6
    vpmulld     %ymm14, %ymm13, %ymm15
    vpaddd      %ymm15, %ymm7, %ymm7

    movzbl      16(%rdi), %eax
    vmovd       %eax, %xmm14
    vpbroadcastd %xmm14, %ymm14
    vpmulld     %ymm14, %ymm12, %ymm15
    vpaddd      %ymm15, %ymm8, %ymm8
    vpmulld     %ymm14, %ymm13, %ymm15
    vpaddd      %ymm15, %ymm9, %ymm9

    movzbl      17(%rdi), %eax
    vmovd       %eax, %xmm14
    vpbroadcastd %xmm14, %ymm14
    vpmulld     %ymm14, %ymm12, %ymm15
    vpaddd      %ymm15, %ymm10, %ymm10
    vpmulld     %ymm14, %ymm13, %ymm15
    vpaddd      %ymm15, %ymm11, %ymm11

    vpmovzxbd   -80(%rsi),  %ymm12  /* reload B for K-iter 3 */
    vpmovzxbd   -72(%rsi),  %ymm13

    /* K-iteration 3 */
    prefetcht0 128(%rsi)

    movzbl      18(%rdi), %eax
    vmovd       %eax, %xmm14
    vpbroadcastd %xmm14, %ymm14
    vpmulld     %ymm14, %ymm12, %ymm15
    vpaddd      %ymm15, %ymm0, %ymm0
    vpmulld     %ymm14, %ymm13, %ymm15
    vpaddd      %ymm15, %ymm1, %ymm1

    movzbl      19(%rdi), %eax
    vmovd       %eax, %xmm14
    vpbroadcastd %xmm14, %ymm14
    vpmulld     %ymm14, %ymm12, %ymm15
    vpaddd      %ymm15, %ymm2, %ymm2
    vpmulld     %ymm14, %ymm13, %ymm15
    vpaddd      %ymm15, %ymm3, %ymm3

    movzbl      20(%rdi), %eax
    vmovd       %eax, %xmm14
    vpbroadcastd %xmm14, %ymm14
    vpmulld     %ymm14, %ymm12, %ymm15
    vpaddd      %ymm15, %ymm4, %ymm4
    vpmulld     %ymm14, %ymm13, %ymm15
    vpaddd      %ymm15, %ymm5, %ymm5

    movzbl      21(%rdi), %eax
    vmovd       %eax, %xmm14
    vpbroadcastd %xmm14, %ymm14
    vpmulld     %ymm14, %ymm12, %ymm15
    vpaddd      %ymm15, %ymm6, %ymm6
    vpmulld     %ymm14, %ymm13, %ymm15
    vpaddd      %ymm15, %ymm7, %ymm7

    movzbl      22(%rdi), %eax
    vmovd       %eax, %xmm14
    vpbroadcastd %xmm14, %ymm14
    vpmulld     %ymm14, %ymm12, %ymm15
    vpaddd      %ymm15, %ymm8, %ymm8
    vpmulld     %ymm14, %ymm13, %ymm15
    vpaddd      %ymm15, %ymm9, %ymm9

    movzbl      23(%rdi), %eax
    vmovd       %eax, %xmm14
    vpbroadcastd %xmm14, %ymm14
    vpmulld     %ymm14, %ymm12, %ymm15
    vpaddd      %ymm15, %ymm10, %ymm10
    vpmulld     %ymm14, %ymm13, %ymm15
    vpaddd      %ymm15, %ymm11, %ymm11

    /* --- Pointer advance (once per 4-unroll) --- */
    add     $24, %rdi                /* A += 4 * MR * sizeof(uint8_t) = 4*6*1 = 24  */
    add     $64, %rsi                /* B += 4 * NR * sizeof(uint8_t) = 4*16*1 = 64 */

    /* Reload B for next group (using biased pointer) */
    vpmovzxbd -128(%rsi), %ymm12
    vpmovzxbd -120(%rsi), %ymm13

    dec     %rdx
    jnz     .Lu8_k_loop

    /* --- Remainder K-loop (kc % 4) --- */
.Lu8_k_left:
    mov     %rcx, %rdx
    and     $3, %rdx                 /* rdx = kc % 4 */
    jz      .Lu8_store

    .p2align 4
.Lu8_k_left_loop:
    /* Single K-iteration using pre-loaded B (no prefetch) */
    movzbl      0(%rdi), %eax
    vmovd       %eax, %xmm14
    vpbroadcastd %xmm14, %ymm14
    vpmulld     %ymm14, %ymm12, %ymm15
    vpaddd      %ymm15, %ymm0, %ymm0
    vpmulld     %ymm14, %ymm13, %ymm15
    vpaddd      %ymm15, %ymm1, %ymm1

    movzbl      1(%rdi), %eax
    vmovd       %eax, %xmm14
    vpbroadcastd %xmm14, %ymm14
    vpmulld     %ymm14, %ymm12, %ymm15
    vpaddd      %ymm15, %ymm2, %ymm2
    vpmulld     %ymm14, %ymm13, %ymm15
    vpaddd      %ymm15, %ymm3, %ymm3

    movzbl      2(%rdi), %eax
    vmovd       %eax, %xmm14
    vpbroadcastd %xmm14, %ymm14
    vpmulld     %ymm14, %ymm12, %ymm15
    vpaddd      %ymm15, %ymm4, %ymm4
    vpmulld     %ymm14, %ymm13, %ymm15
    vpaddd      %ymm15, %ymm5, %ymm5

    movzbl      3(%rdi), %eax
    vmovd       %eax, %xmm14
    vpbroadcastd %xmm14, %ymm14
    vpmulld     %ymm14, %ymm12, %ymm15
    vpaddd      %ymm15, %ymm6, %ymm6
    vpmulld     %ymm14, %ymm13, %ymm15
    vpaddd      %ymm15, %ymm7, %ymm7

    movzbl      4(%rdi), %eax
    vmovd       %eax, %xmm14
    vpbroadcastd %xmm14, %ymm14
    vpmulld     %ymm14, %ymm12, %ymm15
    vpaddd      %ymm15, %ymm8, %ymm8
    vpmulld     %ymm14, %ymm13, %ymm15
    vpaddd      %ymm15, %ymm9, %ymm9

    movzbl      5(%rdi), %eax
    vmovd       %eax, %xmm14
    vpbroadcastd %xmm14, %ymm14
    vpmulld     %ymm14, %ymm12, %ymm15
    vpaddd      %ymm15, %ymm10, %ymm10
    vpmulld     %ymm14, %ymm13, %ymm15
    vpaddd      %ymm15, %ymm11, %ymm11

    add     $6, %rdi                 /* A += MR * sizeof(uint8_t) = 6*1 = 6 */
    add     $16, %rsi                /* B += NR * sizeof(uint8_t) = 16*1 = 16 */
    vpmovzxbd -128(%rsi), %ymm12     /* reload B (biased) */
    vpmovzxbd -120(%rsi), %ymm13
    dec     %rdx
    jnz     .Lu8_k_left_loop

    /* --- C prefetch refresh (before store) --- */
.Lu8_store:
    prefetcht0  (%rbx)
    prefetcht0  (%r10)
    prefetcht0  (%r11)
    prefetcht0  (%r12)
    prefetcht0  (%r13)
    prefetcht0  (%rbp)

    /* --- Store to C: the low 8 bits of 16 x 32-bit sums --- */

    /* The pack instructions saturate, so clear the upper 24 bits first. Two
     * rows go through one 8-bit pack, which keeps this as short as a
     * saturating store. */
    vpcmpeqd     %ymm13, %ymm13, %ymm13
    vpsrld       $24, %ymm13, %ymm13     /* 0xFF in every 32-bit lane */

    /* Rows 0 and 1: ymm0 to ymm3 */
    vpand        %ymm13, %ymm0, %ymm0
    vpand        %ymm13, %ymm1, %ymm1
    vpand        %ymm13, %ymm2, %ymm2
    vpand        %ymm13, %ymm3, %ymm3
    vpackusdw    %ymm1, %ymm0, %ymm14
    vpackusdw    %ymm3, %ymm2, %ymm15
    vpackuswb    %ymm15, %ymm14, %ymm14
    /* Each half of ymm14 holds 4 bytes of every accumulator. Pair them up. */
    vextracti128 $1, %ymm14, %xmm15
    vpunpckldq   %xmm15, %xmm14, %xmm12
    vpunpckhdq   %xmm15, %xmm14, %xmm14
    vmovdqu      %xmm12, (%rbx)
    vmovdqu      %xmm14, (%r10)

    /* Rows 2 and 3: ymm4 to ymm7 */
    vpand        %ymm13, %ymm4, %ymm4
    vpand        %ymm13, %ymm5, %ymm5
    vpand        %ymm13, %ymm6, %ymm6
    vpand        %ymm13, %ymm7, %ymm7
    vpackusdw    %ymm5, %ymm4, %ymm14
    vpackusdw    %ymm7, %ymm6, %ymm15
    vpackuswb    %ymm15, %ymm14, %ymm14
    vextracti128 $1, %ymm14, %xmm15
    vpunpckldq   %xmm15, %xmm14, %xmm12
    vpunpckhdq   %xmm15, %xmm14, %xmm14
    vmovdqu      %xmm12, (%r11)
    vmovdqu      %xmm14, (%r12)

    /* Rows 4 and 5: ymm8 to ymm11 */
    vpand        %ymm13, %ymm8, %ymm8
    vpand        %ymm13, %ymm9, %ymm9
    vpand        %ymm13, %ymm10, %ymm10
    vpand        %ymm13, %ymm11, %ymm11
    vpackusdw    %ymm9, %ymm8, %ymm14
    vpackusdw    %ymm11, %ymm10, %ymm15
    vpackuswb    %ymm15, %ymm14, %ymm14
    vextracti128 $1, %ymm14, %xmm15
    vpunpckldq   %xmm15, %xmm14, %xmm12
    vpunpckhdq   %xmm15, %xmm14, %xmm14
    vmovdqu      %xmm12, (%r13)
    vmovdqu      %xmm14, (%rbp)

    /* --- epilogue --- */
    vzeroupper
    pop     %r13
    pop     %r12
    pop     %rbp
    pop     %rbx
    WIN64_RESTORE
    ret

    END_FUNC(numc_gemm_ukernel_u8_6x16_avx2)

GNU_STACK_NOTE
#endif /* __x86_64__ || _M_X64 */
