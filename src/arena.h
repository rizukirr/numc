/*
 * Copyright (c) 2025 Rizki <rizkirr.xyz@gmail.com>
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

#ifndef ARENA_H
#define ARENA_H

#ifdef __cplusplus
extern "C" {
#endif

#include <assert.h>
#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#ifdef _WIN32
#include <windows.h>

#define MALLOC(size) HeapAlloc(GetProcessHeap(), 0, (size))
#define CALLOC(count, size) \
  HeapAlloc(GetProcessHeap(), HEAP_ZERO_MEMORY, (count) * (size))
#define REALLOC(ptr, size)                                 \
  ((ptr) ? HeapReAlloc(GetProcessHeap(), 0, (ptr), (size)) \
         : HeapAlloc(GetProcessHeap(), 0, (size)))
#define FREE(ptr)                           \
  do {                                      \
    if (ptr)                                \
      HeapFree(GetProcessHeap(), 0, (ptr)); \
  } while (0)

#else /* Linux / macOS / POSIX */
#include <stdlib.h>
#define MALLOC(size)        malloc(size)
#define CALLOC(count, size) calloc(count, size)
#define REALLOC(ptr, size)  realloc(ptr, size)
#define FREE(ptr)           free(ptr)

#endif

/* Under AddressSanitizer only the bytes that arena_alloc() handed out may be
 * touched, and a gap after each allocation catches overruns into the next one.
 */
#if defined(__SANITIZE_ADDRESS__)
#define ARENA_ASAN
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#define ARENA_ASAN
#endif
#endif

#ifdef ARENA_ASAN
#include <sanitizer/asan_interface.h>
#define ARENA_GAP              ((size_t)64) /* widest x86 vector */
#define ARENA_POISON(ptr, n)   ASAN_POISON_MEMORY_REGION(ptr, n)
#define ARENA_UNPOISON(ptr, n) ASAN_UNPOISON_MEMORY_REGION(ptr, n)
#else
#define ARENA_GAP              ((size_t)0)
#define ARENA_POISON(ptr, n)   ((void)0)
#define ARENA_UNPOISON(ptr, n) ((void)0)
#endif

/* Allocator that hands out memory from large blocks and frees it all at once.
 */
typedef struct Arena Arena;

/* A saved position. Restoring it frees everything allocated later. */
typedef struct ArenaCheckpoint {
  struct ArenaBlock *block; // Block pointer at checkpoint
  size_t index;             // Index within block at checkpoint
} ArenaCheckpoint;

/* The first block is allocated on the first arena_alloc(). */
Arena *arena_create(size_t default_block_size);

/* alignment must be a power of two. nullptr on failure. */
void *arena_alloc(Arena *arena, size_t size, size_t alignment);

/* Forget all allocations but keep the blocks for reuse. */
void arena_reset(Arena *arena);

/* Free the arena and everything in it. */
void arena_free(Arena *arena);

/* Save the current position. Checkpoints can be nested. */
ArenaCheckpoint arena_checkpoint(Arena *arena);

/* Free everything allocated after the checkpoint. It must come from this arena,
 * and arena_reset() or arena_free() makes it invalid. */
void arena_restore(Arena *arena, ArenaCheckpoint checkpoint);

/* Is ptr, a position in the arena, at or after the checkpoint? Everything is
 * after an empty checkpoint. */
bool arena_is_after(ArenaCheckpoint checkpoint, const void *ptr);

#ifdef ARENA_IMPLEMENTATION

/* index is the number of bytes of data already used. */
#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4200) /* C99 flexible array member */
#endif
struct ArenaBlock {
  struct ArenaBlock *next;
  size_t capacity;
  size_t index;
  uint8_t data[];
};
#ifdef _MSC_VER
#pragma warning(pop)
#endif


struct Arena {
  struct ArenaBlock *head;
  struct ArenaBlock *current;
  size_t default_block_size;
};

/* Bytes needed to move ptr up to a multiple of alignment, a power of two. */
static size_t align_up(uintptr_t ptr, size_t alignment) {
  return ((size_t)0 - (size_t)ptr) & (alignment - 1);
}

static bool arena_add_overflow(size_t a, size_t b, size_t *out) {
  if (a > SIZE_MAX - b)
    return true;
  *out = a + b;
  return false;
}

static bool arena_mul_overflow(size_t a, size_t b, size_t *out) {
  if (a != 0 && b > SIZE_MAX / a)
    return true;
  *out = a * b;
  return false;
}

static bool arena_min_needed(size_t size, size_t alignment, size_t *out) {
  return !arena_add_overflow(size, alignment - 1, out);
}

/* capacity is the preferred size. If it cannot be allocated, the block gets
 * min_needed bytes instead. */
static struct ArenaBlock *arena_block_create(size_t capacity,
                                             size_t min_needed) {
  size_t total_size = 0;
  if (arena_add_overflow(sizeof(struct ArenaBlock), capacity, &total_size))
    return nullptr;

  struct ArenaBlock *block = (struct ArenaBlock *)MALLOC(total_size);
  if (!block)
    return min_needed < capacity ? arena_block_create(min_needed, min_needed)
                                 : nullptr;

  block->next = nullptr;
  block->capacity = capacity;
  block->index = 0;
  ARENA_POISON(block->data, capacity);
  return block;
}

Arena *arena_create(size_t default_block_size) {
  if (default_block_size == 0)
    return nullptr;

  Arena *arena = (Arena *)CALLOC(1, sizeof(Arena));
  if (!arena)
    return nullptr;

  arena->default_block_size = default_block_size;
  return arena;
}

void *arena_alloc(Arena *arena, size_t size, size_t alignment) {
  if (!arena || size == 0 || alignment == 0)
    return nullptr;

  // Ensure alignment is power of two.
  if (alignment & (alignment - 1))
    return nullptr;

  size_t reserved = 0;
  size_t min_needed = 0;
  if (arena_add_overflow(size, ARENA_GAP, &reserved) ||
      !arena_min_needed(reserved, alignment, &min_needed))
    return nullptr;

  // Lazily allocate first block.
  if (!arena->current) {
    size_t block_size = (min_needed > arena->default_block_size)
                            ? min_needed
                            : arena->default_block_size;
    struct ArenaBlock *block = arena_block_create(block_size, min_needed);
    if (!block)
      return nullptr;
    arena->head = arena->current = block;
  }

  for (;;) {
    // Compute padding for alignment in the current block.
    uintptr_t current_ptr =
        (uintptr_t)(arena->current->data + arena->current->index);
    size_t padding = align_up(current_ptr, alignment);

    size_t used = 0;
    if (arena_add_overflow(arena->current->index, padding, &used) ||
        arena_add_overflow(used, reserved, &used))
      return nullptr;

    if (used <= arena->current->capacity) {
      arena->current->index += padding;
      void *ptr = arena->current->data + arena->current->index;
      arena->current->index += reserved;
      ARENA_UNPOISON(ptr, size);
      return ptr;
    }

    // Reuse existing next block (important after arena_reset()).
    if (arena->current->next) {
      arena->current = arena->current->next;
      continue;
    }

    size_t next_capacity = arena->current->capacity;
    if (next_capacity < arena->default_block_size)
      next_capacity = arena->default_block_size;
    size_t doubled = 0;
    if (!arena_mul_overflow(next_capacity, (size_t)2, &doubled) &&
        doubled > next_capacity)
      next_capacity = doubled;
    if (next_capacity < min_needed)
      next_capacity = min_needed;

    struct ArenaBlock *new_block =
        arena_block_create(next_capacity, min_needed);
    if (!new_block)
      return nullptr;

    arena->current->next = new_block;
    arena->current = new_block;
  }
}

void arena_reset(Arena *arena) {
  if (!arena)
    return;

  struct ArenaBlock *block = arena->head;
  while (block) {
    block->index = 0;
    ARENA_POISON(block->data, block->capacity);
    block = block->next;
  }
  arena->current = arena->head;
}

void arena_free(Arena *arena) {
  if (!arena)
    return;

  struct ArenaBlock *block = arena->head;
  while (block) {
    struct ArenaBlock *next = block->next;
    FREE(block);
    block = next;
  }
  FREE(arena);
}

ArenaCheckpoint arena_checkpoint(Arena *arena) {
  assert(arena != nullptr && "arena_checkpoint: arena is NULL");

  ArenaCheckpoint cp = {};
  if (!arena->current) {
    // Arena not yet allocated - return zero checkpoint (valid for initial
    // state)
    return cp;
  }

  cp.block = arena->current;
  cp.index = arena->current->index;
  return cp;
}

void arena_restore(Arena *arena, ArenaCheckpoint checkpoint) {
  assert(arena != nullptr && "arena_restore: arena is NULL");

  // Restore to initial empty state (checkpoint taken before first allocation).
  if (checkpoint.block == nullptr) {
    assert(checkpoint.index == 0 &&
           "arena_restore: invalid empty-state checkpoint index");
    struct ArenaBlock *block = arena->head;
    while (block) {
      struct ArenaBlock *next = block->next;
      FREE(block);
      block = next;
    }
    arena->head = nullptr;
    arena->current = nullptr;
    return;
  }

// Debug validation: ensure checkpoint belongs to this arena
#ifndef NDEBUG
  struct ArenaBlock *block = arena->head;
  bool found = false;
  while (block) {
    if (block == checkpoint.block) {
      found = true;
      break;
    }
    block = block->next;
  }
  assert(found && "arena_restore: checkpoint does not belong to this arena");
  assert(checkpoint.index <= checkpoint.block->capacity &&
         "arena_restore: checkpoint index is invalid");
#endif

  // Free blocks allocated after checkpoint to avoid memory leak
  struct ArenaBlock *orphan = checkpoint.block->next;
  while (orphan) {
    struct ArenaBlock *next = orphan->next;
    FREE(orphan);
    orphan = next;
  }
  checkpoint.block->next = nullptr;

  // Reset current block to checkpoint position
  checkpoint.block->index = checkpoint.index;
  ARENA_POISON(checkpoint.block->data + checkpoint.index,
               checkpoint.block->capacity - checkpoint.index);
  arena->current = checkpoint.block;
}

bool arena_is_after(ArenaCheckpoint checkpoint, const void *ptr) {
  if (!checkpoint.block)
    return true;

  uintptr_t address = (uintptr_t)ptr;
  size_t index = checkpoint.index;
  for (const struct ArenaBlock *block = checkpoint.block; block;
       block = block->next) {
    uintptr_t begin = (uintptr_t)block->data;
    // The end counts too: it is the position of a full block.
    if (address >= begin + index && address <= begin + block->capacity)
      return true;
    index = 0;
  }
  return false;
}

#endif // ARENA_IMPLEMENTATION

#ifdef __cplusplus
}
#endif

#endif // ARENA_H
