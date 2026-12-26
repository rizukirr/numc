#define ARENA_IMPLEMENTATION
#include "arena.h"

#include "../helpers.h"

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

int main(void) {
  int passes = 0, fails = 0;
  printf("=== test_arena ===\n");

  RUN_TEST(test_first_block_falls_back);
  RUN_TEST(test_later_block_falls_back);
  RUN_TEST(test_impossible_size_leaves_arena_usable);

  printf("\n%d passed, %d failed\n", passes, fails);
  return fails > 0;
}
