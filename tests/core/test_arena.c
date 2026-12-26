#define ARENA_IMPLEMENTATION
#include "arena.h"

#include "../helpers.h"

#if defined(__SANITIZE_ADDRESS__)
#define TEST_ASAN
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#define TEST_ASAN
#endif
#endif

#ifdef TEST_ASAN
#include <sanitizer/asan_interface.h>
#endif

/* ASan aborts on a huge malloc unless told to return null like the system one.
 */
const char *__asan_default_options(void) {
  return "allocator_may_return_null=1";
}

/* No platform can allocate the preferred block of this arena, so every block it
 * gets is the needed-size fallback. */
#define UNALLOCATABLE (SIZE_MAX / 4)

static int test_first_block_falls_back(void) {
  Arena *arena = arena_create(UNALLOCATABLE);
  ASSERT_MSG(arena, "arena_create failed");

  uint8_t *p = arena_alloc(arena, 100, 64);
  ASSERT_MSG(p, "first block did not fall back");
  ASSERT_MSG((uintptr_t)p % 64 == 0, "pointer is not 64 byte aligned");
  memset(p, 0xAB, 100);

  arena_free(arena);
  return 0;
}

static int test_later_block_falls_back(void) {
  Arena *arena = arena_create(UNALLOCATABLE);
  ASSERT_MSG(arena, "arena_create failed");

  uint8_t *first = arena_alloc(arena, 64, 8);
  ASSERT_MSG(first, "first block did not fall back");
  memset(first, 0x11, 64);

  uint8_t *second = arena_alloc(arena, 256, 64);
  ASSERT_MSG(second, "later block did not fall back");
  ASSERT_MSG((uintptr_t)second % 64 == 0, "pointer is not 64 byte aligned");
  memset(second, 0x22, 256);

  for (int i = 0; i < 64; i++)
    ASSERT_MSG(first[i] == 0x11, "first block data changed");

  arena_free(arena);
  return 0;
}

static int test_impossible_size_leaves_arena_usable(void) {
  Arena *arena = arena_create(UNALLOCATABLE);
  ASSERT_MSG(arena, "arena_create failed");

  ASSERT_MSG(!arena_alloc(arena, UNALLOCATABLE, 8),
             "impossible first allocation succeeded");
  uint8_t *p = arena_alloc(arena, 64, 8);
  ASSERT_MSG(p, "arena unusable after failed first allocation");
  memset(p, 0x33, 64);

  ASSERT_MSG(!arena_alloc(arena, UNALLOCATABLE, 8),
             "impossible later allocation succeeded");
  uint8_t *q = arena_alloc(arena, 64, 8);
  ASSERT_MSG(q, "arena unusable after failed later allocation");
  memset(q, 0x44, 64);

  for (int i = 0; i < 64; i++)
    ASSERT_MSG(p[i] == 0x33, "earlier data changed");

  arena_free(arena);
  return 0;
}

static int test_is_after_compares_positions(void) {
  Arena *arena = arena_create(4096);
  ASSERT_MSG(arena, "arena_create failed");
  ArenaCheckpoint empty = arena_checkpoint(arena);

  uint8_t *first = arena_alloc(arena, 64, 8);
  ArenaCheckpoint cp = arena_checkpoint(arena);
  uint8_t *second = arena_alloc(arena, 64, 8);
  uint8_t *later = arena_alloc(arena, 8192, 8); /* needs a second block */
  ArenaCheckpoint in_later = arena_checkpoint(arena);
  ASSERT_MSG(first && second && later, "arena_alloc failed");

  ASSERT_MSG(arena_is_after(empty, first), "nothing is before an empty one");
  ASSERT_MSG(!arena_is_after(cp, first), "older pointer counts as after");
  ASSERT_MSG(arena_is_after(cp, cp.block->data + cp.index),
             "the checkpoint itself counts as before");
  ASSERT_MSG(arena_is_after(cp, second), "newer pointer counts as before");
  ASSERT_MSG(arena_is_after(cp, cp.block->data + cp.block->capacity),
             "the end of the block counts as before");
  ASSERT_MSG(arena_is_after(cp, later), "later block counts as before");
  ASSERT_MSG(!arena_is_after(in_later, second),
             "earlier block counts as after");
  ASSERT_MSG(!arena_is_after(in_later, later),
             "older pointer in the second block counts as after");

  arena_free(arena);
  return 0;
}

#ifdef TEST_ASAN
static bool all_poisoned(const uint8_t *p, size_t n) {
  for (size_t i = 0; i < n; i++)
    if (!__asan_address_is_poisoned(p + i))
      return false;
  return true;
}

static bool all_usable(uint8_t *p, size_t n) {
  return !__asan_region_is_poisoned(p, n);
}

static int test_gap_after_allocation_is_poisoned(void) {
  Arena *arena = arena_create(4096);
  ASSERT_MSG(arena, "arena_create failed");

  uint8_t *a = arena_alloc(arena, 13, 8);
  uint8_t *b = arena_alloc(arena, 64, 64);
  ASSERT_MSG(a && b, "arena_alloc failed");
  ASSERT_MSG(all_usable(a, 13) && all_usable(b, 64), "allocation is poisoned");
  ASSERT_MSG(all_poisoned(a + 13, 64), "no gap after the first allocation");
  ASSERT_MSG(all_poisoned(b + 64, 64), "no gap after the second allocation");

  arena_free(arena);
  return 0;
}

static int test_rest_of_block_is_poisoned(void) {
  Arena *arena = arena_create(1024);
  ASSERT_MSG(arena, "arena_create failed");

  uint8_t *p = arena_alloc(arena, 16, 8);
  ASSERT_MSG(p, "arena_alloc failed");
  ASSERT_MSG(all_poisoned(p + 16, 1024 - 16), "unused block is addressable");

  arena_free(arena);
  return 0;
}

static int test_restore_poisons_later_allocations(void) {
  Arena *arena = arena_create(1024);
  ASSERT_MSG(arena, "arena_create failed");

  uint8_t *kept = arena_alloc(arena, 13, 8);
  ASSERT_MSG(kept, "arena_alloc failed");
  ArenaCheckpoint cp = arena_checkpoint(arena);
  uint8_t *freed = arena_alloc(arena, 100, 8);
  ASSERT_MSG(freed, "arena_alloc failed");

  arena_restore(arena, cp);
  ASSERT_MSG(all_poisoned(freed, 100), "restored memory is addressable");
  ASSERT_MSG(all_usable(kept, 13), "restore poisoned an older allocation");

  uint8_t *again = arena_alloc(arena, 100, 8);
  ASSERT_MSG(again == freed, "memory was not handed out again");
  ASSERT_MSG(all_usable(again, 100), "reused memory is poisoned");
  memset(again, 0x55, 100);

  arena_free(arena);
  return 0;
}

static int test_reset_poisons_every_block(void) {
  Arena *arena = arena_create(256);
  ASSERT_MSG(arena, "arena_create failed");

  uint8_t *first = arena_alloc(arena, 128, 8);
  uint8_t *second = arena_alloc(arena, 200, 8); /* needs a second block */
  ASSERT_MSG(first && second, "arena_alloc failed");

  arena_reset(arena);
  ASSERT_MSG(all_poisoned(first, 128), "first block is addressable");
  ASSERT_MSG(all_poisoned(second, 200), "second block is addressable");

  uint8_t *first_again = arena_alloc(arena, 128, 8);
  uint8_t *second_again = arena_alloc(arena, 200, 8);
  ASSERT_MSG(first_again == first && second_again == second,
             "blocks were not reused");
  ASSERT_MSG(all_usable(first_again, 128) && all_usable(second_again, 200),
             "reused memory is poisoned");
  memset(first_again, 0x66, 128);
  memset(second_again, 0x77, 200);

  arena_free(arena);
  return 0;
}
#endif

int main(void) {
  int passes = 0, fails = 0;
  printf("=== test_arena ===\n");

  RUN_TEST(test_first_block_falls_back);
  RUN_TEST(test_later_block_falls_back);
  RUN_TEST(test_impossible_size_leaves_arena_usable);
  RUN_TEST(test_is_after_compares_positions);
#ifdef TEST_ASAN
  RUN_TEST(test_gap_after_allocation_is_poisoned);
  RUN_TEST(test_rest_of_block_is_poisoned);
  RUN_TEST(test_restore_poisons_later_allocations);
  RUN_TEST(test_reset_poisons_every_block);
#endif

  printf("\n%d passed, %d failed\n", passes, fails);
  return fails > 0;
}
