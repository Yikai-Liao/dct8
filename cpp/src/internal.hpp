// SPDX-License-Identifier: MIT
// Internal shared declarations for DCT8 v2 compiled translation units.
// Never included from public headers; never includes <hwy/...>.
#pragma once

#include "dct8/jit_abi.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <csetjmp>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(__APPLE__) && defined(__aarch64__)
#include <arm_acle.h>
#define DCT8_FAST_APPLE_ARM64_TSD 1
#else
#define DCT8_FAST_APPLE_ARM64_TSD 0
#endif

#if defined(__GNUC__) || defined(__clang__)
#define DCT8_LIKELY(x)   __builtin_expect(!!(x), 1)
#define DCT8_UNLIKELY(x) __builtin_expect(!!(x), 0)
#define DCT8_HIDDEN      __attribute__((visibility("hidden")))
#define DCT8_NOINLINE    __attribute__((noinline))
#define DCT8_INLINE      inline __attribute__((always_inline))
#define DCT8_NO_ASAN     __attribute__((no_sanitize("address")))
#define DCT8_NO_TSAN     __attribute__((no_sanitize("thread")))
#else
#define DCT8_LIKELY(x)   (x)
#define DCT8_UNLIKELY(x) (x)
#define DCT8_HIDDEN
#define DCT8_NOINLINE
#define DCT8_INLINE      inline
#define DCT8_NO_ASAN
#define DCT8_NO_TSAN
#endif

namespace dct8::detail {

// ----------------------------------------------------------------------------
// Re-entrancy-proof internal allocator (bypasses global ::operator new/delete)
// ----------------------------------------------------------------------------
template <typename T>
struct MallocAllocator {
    using value_type = T;
    MallocAllocator() noexcept = default;
    template <typename U>
    constexpr MallocAllocator(const MallocAllocator<U>&) noexcept {}

    [[nodiscard]] T* allocate(std::size_t n) {
        if (n > (static_cast<std::size_t>(-1) / sizeof(T))) std::abort();
        void* p = nullptr;
        if constexpr (alignof(T) > alignof(std::max_align_t)) {
            if (::posix_memalign(&p, alignof(T), n * sizeof(T)) != 0) std::abort();
        } else {
            p = std::malloc(n == 0 ? 1 : n * sizeof(T));
            if (!p) std::abort();
        }
        return static_cast<T*>(p);
    }

    void deallocate(T* p, std::size_t) noexcept { std::free(p); }

    template <typename U>
    bool operator==(const MallocAllocator<U>&) const noexcept {
        return true;
    }
};

template <typename T>
using InternalVec = std::vector<T, MallocAllocator<T>>;

// Uninitialized inline small-buffer vector (trivially-copyable T) bypassing ::operator new & std::malloc for <= N items.
template <typename T, std::size_t InlineCap>
class SmallInternalVec {
    static_assert(std::is_trivially_copyable_v<T>, "SmallInternalVec requires trivially copyable T");
    static_assert(InlineCap > 0, "SmallInternalVec requires InlineCap > 0");

public:
    SmallInternalVec() noexcept : data_(inline_ptr()), len_(0), cap_(InlineCap) {}
    ~SmallInternalVec() noexcept {
        if (data_ != inline_ptr()) std::free(data_);
    }
    SmallInternalVec(const SmallInternalVec&)            = delete;
    SmallInternalVec& operator=(const SmallInternalVec&) = delete;
    SmallInternalVec(SmallInternalVec&&)                 = delete;
    SmallInternalVec& operator=(SmallInternalVec&&)      = delete;

    [[nodiscard]] bool        empty() const noexcept { return len_ == 0; }
    [[nodiscard]] std::size_t size() const noexcept { return len_; }
    [[nodiscard]] T*          data() noexcept { return data_; }
    [[nodiscard]] const T*    data() const noexcept { return data_; }
    [[nodiscard]] T*          begin() noexcept { return data_; }
    [[nodiscard]] T*          end() noexcept { return data_ + len_; }
    [[nodiscard]] const T*    begin() const noexcept { return data_; }
    [[nodiscard]] const T*    end() const noexcept { return data_ + len_; }
    [[nodiscard]] T&          operator[](std::size_t i) noexcept { return data_[i]; }
    [[nodiscard]] const T&    operator[](std::size_t i) const noexcept { return data_[i]; }
    [[nodiscard]] T&          back() noexcept { return data_[len_ - 1U]; }
    [[nodiscard]] const T&    back() const noexcept { return data_[len_ - 1U]; }

    void clear() noexcept { len_ = 0; }
    void pop_back() noexcept { --len_; }
    void resize(std::size_t n) noexcept {
        if (n > cap_) grow(n);
        len_ = n;
    }
    void reserve(std::size_t n) noexcept {
        if (n > cap_) grow(n);
    }
    void push_back(const T& v) noexcept {
        if (DCT8_UNLIKELY(len_ == cap_)) grow(cap_ * 2U);
        data_[len_++] = v;
    }

private:
    T* inline_ptr() noexcept { return reinterpret_cast<T*>(inline_buf_); }
    const T* inline_ptr() const noexcept { return reinterpret_cast<const T*>(inline_buf_); }

    void grow(std::size_t new_cap) noexcept {
        void* mem = std::malloc(new_cap * sizeof(T));
        if (!mem) std::abort();
        if (len_ > 0) std::memcpy(mem, data_, len_ * sizeof(T));
        if (data_ != inline_ptr()) std::free(data_);
        data_ = static_cast<T*>(mem);
        cap_  = new_cap;
    }

    T*          data_;
    std::size_t len_;
    std::size_t cap_;
    alignas(T) unsigned char inline_buf_[sizeof(T) * InlineCap];
};

// ----------------------------------------------------------------------------
// Core Geometry Constants
// ----------------------------------------------------------------------------
inline constexpr std::size_t   kChunkShift         = DCT8_CHUNK_SHIFT;                // 22
inline constexpr std::size_t   kChunkSize          = static_cast<std::size_t>(DCT8_CHUNK_SIZE); // 4 MiB
inline constexpr std::size_t   kChunkMask          = kChunkSize - 1U;
inline constexpr std::size_t   kBlockShift         = 15;                              // 32 KiB blocks (private geometry)
inline constexpr std::size_t   kBlockSize          = std::size_t{1} << kBlockShift;   // 32 KiB
inline constexpr std::size_t   kBlockMask          = kBlockSize - 1U;
inline constexpr std::size_t   kCardShift          = DCT8_CARD_SHIFT;                 // 9 (512 B)
inline constexpr std::size_t   kCardsPerChunk      = kChunkSize >> kCardShift;        // 8192
inline constexpr std::size_t   kCardsPerBlock      = kBlockSize >> kCardShift;        // 64
inline constexpr std::size_t   kBlocksPerChunk     = kChunkSize >> kBlockShift;       // 128
inline constexpr std::size_t   kHeaderBlocks       = 5;                               // 160 KiB
inline constexpr std::size_t   kChunkHeaderBytes   = kHeaderBlocks * kBlockSize;      // 163,840 B
inline constexpr std::size_t   kDataBlocksPerChunk = kBlocksPerChunk - kHeaderBlocks; // 123
inline constexpr std::size_t   kMaxSpanBytes       = kDataBlocksPerChunk * kBlockSize;// 3,936 KiB
inline constexpr std::size_t   kChunkBitmapBytes   = static_cast<std::size_t>(DCT8_CHUNK_BITMAP_BITS) >> 3; // 8 MiB
inline constexpr std::uint32_t kChunkMagic         = 0x44435438U;                     // "DCT8"

inline constexpr std::size_t   LARGE_HEAD_CARD_IDX    = kChunkHeaderBytes >> kCardShift; // 320 (metas[5])
inline constexpr std::uint32_t PARCEL_OWNER_ID        = 0xFFFFFFFFU;
inline constexpr std::size_t   CHUNK_RADIX_INDEX_BITS = 35U;                          // 57-bit VA / 4 MiB
inline constexpr std::size_t   CHUNK_RADIX_L1_BITS    = 19U;                          // 524,288 * 8 B = 4 MiB
inline constexpr std::size_t   CHUNK_RADIX_L2_BITS    = 16U;                          // 65,536 * 8 B = 512 KiB (256 GiB)
inline constexpr std::size_t   CHUNK_RADIX_L1_ENTRIES = std::size_t{1} << CHUNK_RADIX_L1_BITS;
inline constexpr std::size_t   CHUNK_RADIX_L2_ENTRIES = std::size_t{1} << CHUNK_RADIX_L2_BITS;
inline constexpr std::size_t   CHUNK_RADIX_L2_MASK    = CHUNK_RADIX_L2_ENTRIES - 1U;
inline constexpr std::size_t   READER_EPOCH_SHARDS    = 16U;
inline constexpr std::size_t   TLS_BLOCK_MAG_CAP      = 24U;

inline constexpr std::size_t kMinStrideBytes        = 16;
inline constexpr std::size_t kMaxSmallWords         = 32;  // 256 B
inline constexpr std::size_t kMaxSmallSize          = kMaxSmallWords * 8;
inline constexpr std::size_t kMaxMediumBytes        = 8192;
inline constexpr std::size_t kMaxMediumWords        = kMaxMediumBytes / 8; // 1024
inline constexpr std::size_t kSlotWords             = 32;  // 32 * 64 = 2048 slots max (16 B min stride)
inline constexpr std::size_t WARM_EMPTY_CHUNKS_LOW  = 4;   // 16 MiB steady-state warm chunk floor
inline constexpr std::size_t WARM_EMPTY_CHUNKS_HIGH = 8;   // 32 MiB hysteresis high-water mark before madvise
inline constexpr std::size_t kMediumClassCount      = 20;

inline constexpr std::array<std::uint16_t, kMediumClassCount> kMediumSizeClasses = {
    320,  384,  448,  512,  640,  768,  896,  1024, 1280, 1536,
    1792, 2048, 2560, 3072, 3584, 4096, 5120, 6144, 7168, 8192,
};

inline constexpr std::size_t align_up(std::size_t v, std::size_t a) noexcept {
    return (v + a - 1U) & ~(a - 1U);
}

inline constexpr std::size_t align_block_size(std::size_t bytes) noexcept {
    return align_up(bytes < kBlockSize ? kBlockSize : bytes, kBlockSize);
}

// Lookup Tier-2 geometric class index (0..19) for bytes in (256..8192] with alignment `align`.
inline int medium_class_index(std::size_t bytes, std::size_t align) noexcept {
    const std::size_t eff_align = align < 8U ? 8U : align;
    for (std::size_t i = 0; i < kMediumClassCount; ++i) {
        const std::size_t cls = kMediumSizeClasses[i];
        if (cls >= bytes && (cls & (eff_align - 1U)) == 0) {
            return static_cast<int>(i);
        }
    }
    return -1;
}

// Precomputed exact reciprocal table (`va_pool.cpp`, verified across w = 1..1024)
extern const std::array<std::uint32_t, kMaxMediumWords + 1> kRecip24;

// ----------------------------------------------------------------------------
// OS Virtual Memory & Lightweight L2 Sizing (`os_vm.cpp`)
// ----------------------------------------------------------------------------
void*          os_vm_reserve(std::size_t bytes, bool noreserve) noexcept;
void*          os_vm_reserve_aligned(std::size_t bytes, std::size_t align, bool noreserve) noexcept;
void           os_vm_release(void* ptr, std::size_t bytes) noexcept;
void           os_vm_discard_pages(void* ptr, std::size_t bytes) noexcept;
std::size_t    os_vm_page_size() noexcept;
std::uintptr_t os_thread_stack_top() noexcept;

struct CacheSizing {
    std::size_t l2_bytes              = 4ULL << 20;
    std::size_t default_eden_bytes    = 2ULL << 20;
    std::size_t default_collect_bytes = 32ULL << 20;
};

const CacheSizing& detected_cache_sizing() noexcept;

// ----------------------------------------------------------------------------
// Inline 4 MiB Self-Describing Chunk & Unified BlockMeta (recip24 == 0 for Spans)
// ----------------------------------------------------------------------------
enum ChunkKind : std::uint8_t {
    kChunkInvalid   = 0,
    kChunkNormal    = 1,
    kChunkLargeSpan = 2,
};

enum BlockKind : std::uint8_t {
    kBlockFree         = 0,
    kBlockStride       = 1,
    kBlockSpanHead     = 2,
    kBlockSpanFollower = 3,
    kBlockLargeSpan    = 4,
};

enum WpBlockState : std::uint8_t {
    kWpNursery      = 0,
    kWpMatureClean  = 1,
    kWpMatureNoScan = 2,
};

// Bit layout of BlockMeta::manual_state (single 64-bit lock-free atomic)
inline constexpr std::uint64_t kManualFreedMask  = 0xFFFFULL;
inline constexpr std::uint64_t kManualAllocShift = 16U;
inline constexpr std::uint64_t kManualRetired    = 1ULL << 32;
inline constexpr std::uint64_t kManualOrphaned   = 1ULL << 33;
inline constexpr std::uint64_t kManualReclaimed  = 1ULL << 34;

struct ThreadSlot;

// 128-byte aligned to eliminate cross-heap atomic false sharing on live_bytes.
struct alignas(128) ManualLedger {
    std::atomic<std::int64_t>  live_bytes{0};
    std::atomic<std::uint32_t> active_refs{1}; // +1 for owning heap; +1 per live MANUAL block/span
    std::atomic<std::uint8_t>  orphaned{0};
    ManualLedger*              next_orphaned = nullptr;
};

// Packed scan metadata for CONTIGUOUS_RANGE and TAGGED_SLOTS (fits in uint64_t)
inline std::uint64_t pack_scan_range(std::uint16_t start_off,
                                     std::uint16_t count_off,
                                     std::uint8_t  count_bytes) noexcept {
    return static_cast<std::uint64_t>(start_off)
           | (static_cast<std::uint64_t>(count_off) << 16)
           | (static_cast<std::uint64_t>(count_bytes) << 32);
}

inline std::uint64_t pack_scan_tagged(std::uint16_t tag_off,
                                      std::uint16_t slots_off,
                                      std::uint8_t  bits_per_slot,
                                      std::uint8_t  ptr_tag,
                                      std::uint8_t  max_slots) noexcept {
    return static_cast<std::uint64_t>(tag_off)
           | (static_cast<std::uint64_t>(slots_off) << 16)
           | (static_cast<std::uint64_t>(bits_per_slot) << 32)
           | (static_cast<std::uint64_t>(ptr_tag) << 40)
           | (static_cast<std::uint64_t>(max_slots) << 48);
}

struct alignas(64) BlockMeta {
    // Cache line 0 (+0 .. +63): hottest non-atomic mark, unified span range, and lazy-sweep fields
    std::uintptr_t            block_addr       = 0;
    std::size_t               span_bytes       = 0; // 64-bit payload size when recip24 == 0 (Tier-3 & kBlockLargeSpan)
    std::uint64_t              slot_ptr_mask    = 0;
    std::atomic<std::uint32_t> owner_heap_id{0};
    std::uint32_t              recip24          = 0; // 0 => single-object span (Tier-3 or kBlockLargeSpan)
    std::uint16_t              word_stride      = 2;
    std::uint16_t              byte_stride      = 16;
    std::uint16_t              capacity         = 0;
    std::uint16_t              bitmap_words     = 0;
    std::uint16_t              type_id          = 0;
    std::uint16_t              live_slots       = 0;
    std::uint16_t              search_word      = 0;
    std::atomic<std::uint8_t>  block_kind{kBlockFree};
    std::uint8_t              reclaim_mode     = DCT8_RECLAIM_TRACED;
    std::uint8_t              scan_kind        = DCT8_SCAN_CONSERVATIVE;
    std::uint8_t              wp_state         = kWpNursery;
    std::uint8_t              touched_epoch    = 0;
    std::uint8_t              in_mark_queue    = 0;
    std::uint8_t              needs_lazy_sweep = 0;
    std::uint8_t              survive_age      = 0;
    std::uint8_t              span_blocks      = 0; // block count on head, delta to head on follower
    std::uint8_t              is_recycled      = 0;
    std::uint8_t              is_noscan        = 0;
    std::atomic<std::uint8_t> needs_finalize{0};    // cross-thread latch for TRACED_LAZY_FIN
    std::uint8_t              in_heap_list        = 0;
    std::uint8_t              mark_clean          = 0; // 1 iff mark_bits & pending_slots are all zero
    std::uint8_t              alloc_bits_deferred = 0; // 1 iff parcel builder defers alloc_bits[0..used) to trim
    std::uint8_t              used_alloc_words    = 0; // upper bound of non-zero alloc_bits words when mark_clean==1
    std::uint8_t              pad0_[2]{};

    // Cache line 1 (+64 .. +127): intrusive links, lock-free manual state, and callbacks
    alignas(64) std::atomic<std::uint64_t> manual_state{0};
    ManualLedger*                          manual_ledger = nullptr;
    BlockMeta*                             next_block    = nullptr; // intrusive heap/parcel/span list
    BlockMeta*                             next_gen      = nullptr; // intrusive nursery/mature/empty list
    BlockMeta*                             next_recycle  = nullptr; // intrusive recyclable list
    std::uint64_t                          fast_full_tag = 0;
    dct8_finalize_fn                       finalize_fn   = nullptr;
    dct8_trace_fn                          trace_fn      = nullptr;

    // Cache lines 2..3 (+128 .. +255): auxiliary scan descriptor + padding to +256
    alignas(64) std::uint64_t              scan_aux      = 0;
    std::uint8_t                           reserved_[120]{};

    // Pure non-atomic bitmaps (+256 .. +1023): 3 x 256 B = 768 B (total sizeof == 1024 B exact!)
    alignas(64) std::uint64_t              alloc_bits[kSlotWords]{};
    alignas(64) std::uint64_t              mark_bits[kSlotWords]{};
    alignas(64) std::uint64_t              pending_slots[kSlotWords]{};
};

static_assert(sizeof(BlockMeta) == 1024, "BlockMeta must be exactly 1024 B");
static_assert(alignof(BlockMeta) == 64, "BlockMeta must be 64-byte aligned");

struct alignas(64) ChunkHeader {
    std::uint32_t magic           = 0;
    std::uint8_t  kind            = kChunkInvalid;
    std::uint8_t  pages_discarded = 0;
    std::uint8_t  in_warm_cache   = 0;
    std::uint8_t  in_discard_list = 0;
    std::uint32_t owner_heap_id   = 0; // Used for kChunkLargeSpan
    std::uint32_t span_chunks     = 1; // 1 for kChunkNormal; >= 2 for kChunkLargeSpan
    std::size_t   mmap_bytes      = kChunkSize;

    // kChunkNormal block allocator (protected by GlobalChunkPool::pool_mtx)
    std::uint64_t free_lo         = 0; // bits 5..63 = data blocks 5..63
    std::uint64_t free_hi         = 0; // bits 0..63 = data blocks 64..127
    std::uint32_t alloc_count     = 0; // 0..123
    std::uint32_t pad0_           = 0;
};

static_assert(sizeof(ChunkHeader) <= 24576, "ChunkHeader must fit inside 24 KiB");

struct ChunkLayout {
    std::uint8_t cards[kCardsPerChunk];  // +0 .. +8191 (8 KiB)
    ChunkHeader  header;                 // +8192 .. +32767 (24 KiB reserved)
    std::uint8_t pad_header_[32768U - kCardsPerChunk - sizeof(ChunkHeader)];
    BlockMeta    metas[kBlocksPerChunk]; // +32768 .. +163839 (128 KiB = 128 x 1 KiB)
};

static_assert(offsetof(ChunkLayout, cards) == 0, "cards must start at chunk +0");
static_assert(offsetof(ChunkLayout, header) == 8192, "header must start at chunk +8192");
static_assert(offsetof(ChunkLayout, metas) == 32768, "metas must start at chunk +32768");
static_assert(sizeof(ChunkLayout) == kChunkHeaderBytes, "ChunkLayout must be exactly 160 KiB");

DCT8_INLINE ChunkLayout* chunk_layout_from_addr(std::uintptr_t addr) noexcept {
    return reinterpret_cast<ChunkLayout*>(addr & ~kChunkMask);
}

DCT8_INLINE std::size_t block_idx_from_addr(std::uintptr_t addr) noexcept {
    return (addr & kChunkMask) >> kBlockShift;
}

DCT8_INLINE BlockMeta* block_meta_from_addr(std::uintptr_t addr) noexcept {
    const std::size_t bi = block_idx_from_addr(addr);
    if (DCT8_UNLIKELY(bi < kHeaderBlocks)) return nullptr;
    return &chunk_layout_from_addr(addr)->metas[bi];
}

DCT8_INLINE std::uint8_t* block_cards_ptr(const BlockMeta* m) noexcept {
    const std::size_t bi = block_idx_from_addr(m->block_addr);
    return &chunk_layout_from_addr(m->block_addr)->cards[bi * kCardsPerBlock];
}

// Complete deferred lazy sweep for a surviving non-finalizable stride block in L1.
DCT8_INLINE void finish_lazy_sweep(BlockMeta* m) noexcept {
    if (DCT8_UNLIKELY(m->needs_lazy_sweep != 0U)) {
        const std::uint16_t M    = m->bitmap_words;
        std::uint16_t       live = 0;
        for (std::uint16_t i = 0; i < M; ++i) {
            const std::uint64_t v = std::exchange(m->mark_bits[i], 0ULL);
            m->alloc_bits[i]      = v;
            live += static_cast<std::uint16_t>(std::popcount(v));
        }
        m->live_slots       = live;
        m->needs_lazy_sweep = 0U;
        m->search_word      = 0U;
        m->fast_full_tag    = 0ULL;
        m->is_recycled      = (live > 0U) ? 1U : 0U;
    }
}

// ----------------------------------------------------------------------------
// Lock-Free 2-Level ChunkRadix & SC Reader-Epoch Guard (`va_pool.cpp`)
// ----------------------------------------------------------------------------
struct ChunkRadixL2 {
    std::atomic<ChunkHeader*> entries[CHUNK_RADIX_L2_ENTRIES];
};

struct alignas(64) ReaderEpochShard {
    std::atomic<std::uint32_t> active{0};
};

extern std::atomic<const std::uint64_t*>           g_chunk_bitmap_ptr;
extern std::atomic<std::atomic<ChunkRadixL2*>*>    g_radix_l1_ptr;
extern std::uint32_t                               g_has_multi_chunk_spans_raw;
// Lower 32 bits: live kLargeSpan count; upper 32 bits: monotonic alloc/free sequence counter.
extern std::atomic<std::uint64_t>                  g_large_span_state;
extern std::atomic<std::uint32_t>                  g_active_heap_count;
extern ReaderEpochShard                            g_large_span_readers[READER_EPOCH_SHARDS];

DCT8_INLINE ChunkHeader* radix_lookup_inline(std::uintptr_t addr) noexcept {
    const std::uintptr_t idx = addr >> kChunkShift;
    if (DCT8_UNLIKELY(idx >= (std::uintptr_t{1} << CHUNK_RADIX_INDEX_BITS))) return nullptr;
    const auto* l1 = g_radix_l1_ptr.load(std::memory_order_acquire);
    if (DCT8_UNLIKELY(!l1)) return nullptr;
    const ChunkRadixL2* l2 = l1[idx >> CHUNK_RADIX_L2_BITS].load(std::memory_order_acquire);
    if (DCT8_UNLIKELY(!l2)) return nullptr;
    return l2->entries[idx & CHUNK_RADIX_L2_MASK].load(std::memory_order_acquire);
}

// Formal Bug #4: SC reader-epoch guard draining active cross-thread readers before munmap.
class LargeSpanReaderGuard {
    static constexpr std::size_t NO_SHARD = READER_EPOCH_SHARDS;

public:
    LargeSpanReaderGuard() noexcept = default;
    explicit LargeSpanReaderGuard(bool enter_now) noexcept {
        if (enter_now) enter();
    }
    ~LargeSpanReaderGuard() noexcept { release(); }

    LargeSpanReaderGuard(const LargeSpanReaderGuard&)            = delete;
    LargeSpanReaderGuard& operator=(const LargeSpanReaderGuard&) = delete;

    DCT8_INLINE void enter() noexcept {
        if (shard_ == NO_SHARD) {
            const std::size_t s =
                (reinterpret_cast<std::uintptr_t>(this) >> 6U) & (READER_EPOCH_SHARDS - 1U);
            g_large_span_readers[s].active.fetch_add(1U, std::memory_order_seq_cst);
            shard_ = s;
        }
    }

    DCT8_INLINE void release() noexcept {
        if (DCT8_UNLIKELY(shard_ != NO_SHARD)) {
            g_large_span_readers[shard_].active.fetch_sub(1U, std::memory_order_seq_cst);
            shard_ = NO_SHARD;
        }
    }

    [[nodiscard]] DCT8_INLINE bool is_active() const noexcept { return shard_ != NO_SHARD; }

private:
    std::size_t shard_ = NO_SHARD;
};

const std::uint64_t* global_chunk_bitmap() noexcept;
const std::uint32_t* global_has_multi_chunk_spans_ptr() noexcept;
std::uint32_t        alloc_heap_id() noexcept;
void                 ensure_atfork_registered() noexcept;

struct TypeDesc;

BlockMeta*           pool_alloc_blocks(std::uint32_t heap_id, std::size_t count_blocks) noexcept;
std::size_t          pool_alloc_block_batch(std::uint32_t heap_id, BlockMeta** out, std::size_t max_count) noexcept;
void                 pool_free_blocks(BlockMeta* head, std::size_t count_blocks, bool clear_cards = true) noexcept;
void                 pool_free_block_list(BlockMeta* const* blocks, std::size_t count, bool clear_cards = true) noexcept;
BlockMeta*           pool_alloc_large_span(std::uint32_t   heap_id,
                                           std::size_t     payload_bytes,
                                           std::size_t     align,
                                           const TypeDesc* td,
                                           ManualLedger*   manual_ledger) noexcept;
void                 pool_free_large_span(BlockMeta* meta) noexcept;

void                 pool_register_heap(dct8_heap* heap) noexcept;
void                 pool_unregister_heap(dct8_heap* heap) noexcept;

ManualLedger*        alloc_manual_ledger() noexcept;
void                 orphan_manual_ledger(ManualLedger* ledger) noexcept;
void                 release_manual_ledger(ManualLedger* ledger) noexcept;
std::uint64_t        read_orphaned_manual_bytes() noexcept;

void                 retire_manual_block(BlockMeta* m, std::uint32_t alloc_count, bool orphaned) noexcept;

// Inline bitmap helpers
inline void set_slot_range_bits(std::uint64_t* bits, std::uint32_t s_beg, std::uint32_t s_end) noexcept {
    if (s_beg >= s_end) return;
    const std::uint32_t w0 = s_beg >> 6;
    const std::uint32_t w1 = (s_end - 1U) >> 6;
    if (w0 == w1) {
        const std::uint32_t cnt  = s_end - s_beg;
        const std::uint64_t mask = (cnt == 64U) ? ~0ULL : (((1ULL << cnt) - 1ULL) << (s_beg & 63U));
        bits[w0] |= mask;
        return;
    }
    bits[w0] |= (~0ULL << (s_beg & 63U));
    for (std::uint32_t w = w0 + 1U; w < w1; ++w) bits[w] = ~0ULL;
    const std::uint32_t rem = s_end & 63U;
    bits[w1] |= (rem == 0U) ? ~0ULL : ((1ULL << rem) - 1ULL);
}

inline void fill_alloc_bits_full(std::uint64_t* bits, std::uint32_t cap) noexcept {
    if (cap == 0U) return;
    const std::uint32_t full_words = cap >> 6;
    for (std::uint32_t w = 0U; w < full_words; ++w) bits[w] = ~0ULL;
    const std::uint32_t rem = cap & 63U;
    if (rem != 0U) bits[full_words] = (1ULL << rem) - 1ULL;
}

inline void clear_slot_range_bits(std::uint64_t* bits, std::uint32_t s_beg, std::uint32_t s_end) noexcept {
    if (s_beg >= s_end) return;
    const std::uint32_t w0 = s_beg >> 6;
    const std::uint32_t w1 = (s_end - 1U) >> 6;
    if (w0 == w1) {
        const std::uint32_t cnt  = s_end - s_beg;
        const std::uint64_t mask = (cnt == 64U) ? ~0ULL : (((1ULL << cnt) - 1ULL) << (s_beg & 63U));
        bits[w0] &= ~mask;
        return;
    }
    bits[w0] &= ~(~0ULL << (s_beg & 63U));
    for (std::uint32_t w = w0 + 1U; w < w1; ++w) bits[w] = 0ULL;
    const std::uint32_t rem = s_end & 63U;
    bits[w1] &= ~((rem == 0U) ? ~0ULL : ((1ULL << rem) - 1ULL));
}

// ----------------------------------------------------------------------------
// Per-Heap Type Descriptor & Single-Owner Thread Structures
// ----------------------------------------------------------------------------
struct TypeDesc {
    dct8_type_id     type_id      = 0;
    std::uint16_t    hot_bin      = DCT8_NO_HOT_BIN;
    std::uint32_t    byte_size    = 0;
    std::uint32_t    stride_bytes = 0;
    std::uint16_t    align        = 8;
    std::uint8_t     reclaim_mode = DCT8_RECLAIM_TRACED;
    std::uint8_t     scan_kind    = DCT8_SCAN_CONSERVATIVE;
    std::uint8_t     flags        = 0;
    std::uint8_t     is_noscan    = 0;
    std::uint64_t    bitmap64     = 0;
    std::uint64_t    scan_aux     = 0;
    dct8_trace_fn    trace_fn     = nullptr;
    dct8_finalize_fn finalize_fn  = nullptr;
};

struct BinMeta {
    BlockMeta*    meta        = nullptr;
    std::uint32_t span_end    = 0;
    std::uint32_t alloc_start = 0;
};

// Exposed layout for Layer 2 `scope::make<T>` inline fast path (32 B single-cache-line bins;
// cursor isolated at +0 from limit/mask at +16/+24 to prevent 8B STR -> 16B LDP forwarding stalls!)
struct alignas(32) CppScanBin {
    std::uintptr_t cursor   = 0;
    std::uint64_t  pad_     = 0;
    std::uintptr_t limit    = 0;
    std::uint64_t  ptr_mask = 0;
};

struct alignas(32) CppFinBin {
    std::uintptr_t cursor = 0;
    std::uint64_t  pad_   = 0;
    std::uintptr_t limit  = 0;
    const void*    tag    = nullptr;
};

struct CppFastBins {
    CppScanBin    scan[kMaxSmallWords + 1]{};
    dct8_bump_bin noscan[kMaxSmallWords + 1]{};
    CppFinBin     fin{};
    dct8_bump_bin untyped[kMaxSmallWords + 1]{};
    BinMeta       scan_meta[kMaxSmallWords + 1]{};
    BinMeta       noscan_meta[kMaxSmallWords + 1]{};
    BinMeta       untyped_meta[kMaxSmallWords + 1]{};
    BinMeta       fin_meta{};
    std::uint64_t dirty_scan    = 0;
    std::uint64_t dirty_noscan  = 0;
    std::uint64_t dirty_untyped = 0;
};

struct SavedOuterFrame {
    dct8_heap*   prev_heap = nullptr;
    std::uint8_t kind      = 0; // 1 = root, 2 = same-heap nested, 3 = diff-heap nested
};

// Private per-OS-thread slot with `dct8_thread_hot` embedded at exact offset +0.
struct alignas(64) ThreadSlot {
    dct8_thread_hot hot{}; // +0 .. +319 (EXACT!)

    std::uintptr_t  stack_top         = 0;
    dct8_heap*      parcel_heap_cache = nullptr;
    BlockMeta*      block_mag[TLS_BLOCK_MAG_CAP]{};
    SavedOuterFrame attach_frames[8]{};
    std::uint8_t    block_mag_cnt     = 0;
    std::uint8_t    attach_frame_cnt  = 0;
    bool            in_gc_internal    = false;

    BinMeta         hot_meta[DCT8_HOT_BIN_COUNT]{};
    std::uint32_t   dirty_hot         = 0;

    dct8_bump_bin   medium_bins[kMediumClassCount]{};
    BinMeta         medium_meta[kMediumClassCount]{};
    std::uint32_t   dirty_medium      = 0;

    CppFastBins     cpp_bins{};

    void trim_all_bins(bool orphan_manual) noexcept;
    void drop_all_traced_bins_fast() noexcept;
    void drain_block_mag() noexcept;
};

static_assert(offsetof(ThreadSlot, hot) == 0, "dct8_thread_hot must sit at +0 of ThreadSlot");

// Fast inline TLS accessors (`heap.cpp` defines backing symbols)
#if DCT8_FAST_APPLE_ARM64_TSD
extern std::atomic<pthread_key_t> g_tsd_key_fast;

DCT8_INLINE ThreadSlot* current_thread_slot_try() noexcept {
    const pthread_key_t k = g_tsd_key_fast.load(std::memory_order_relaxed);
    if (DCT8_UNLIKELY(k == 0)) return nullptr;
    std::uintptr_t tsd_base = 0;
    asm("mrs %0, tpidrro_el0\n\tand %0, %0, #-8" : "=r"(tsd_base));
    return static_cast<ThreadSlot*>(reinterpret_cast<void**>(tsd_base)[k]);
}
#else
extern DCT8_HIDDEN constinit thread_local ThreadSlot g_portable_tls;

DCT8_INLINE ThreadSlot* current_thread_slot_try() noexcept {
    return g_portable_tls.hot.chunk_bitmap != nullptr ? &g_portable_tls : nullptr;
}
#endif
ThreadSlot* current_thread_slot_get() noexcept;

// Interposition slow/fast helpers (`heap.cpp` -> `interpose.cpp`)
void* interpose_alloc_slow(std::size_t bytes, std::size_t align) noexcept;

// ----------------------------------------------------------------------------
// Highway Multi-Target Non-Atomic SIMD Mark/Sweep Kernels (`mark_sweep_simd.cpp`)
// ----------------------------------------------------------------------------
struct MarkContext {
    std::uint32_t                     heap_id           = 0;
    std::uintptr_t                    min_addr          = 0;
    std::uintptr_t                    addr_span         = 0;
    const std::uint64_t*              chunk_bitmap      = nullptr;
    std::uint64_t                     start_large_state = 0;
    std::uint8_t                      live_epoch        = 0;
    bool                              minor_gc          = false;
    SmallInternalVec<BlockMeta*, 64>* local_q           = nullptr;
    bool*                             saw_young         = nullptr;
};

void          simd_mark_single_ptr(const MarkContext& ctx, std::uintptr_t cand) noexcept;
void          simd_scan_raw_range(const MarkContext&    ctx,
                                  const std::uintptr_t* lo,
                                  const std::uintptr_t* hi) noexcept;
void          simd_scan_root_range(const MarkContext&    ctx,
                                   const std::uintptr_t* lo,
                                   const std::uintptr_t* hi) noexcept;
void          simd_scan_stride_wavefront(const MarkContext& ctx, BlockMeta* m) noexcept;
void          simd_scan_object_payload(const MarkContext& ctx,
                                       std::uintptr_t     slot_base,
                                       std::size_t        slot_bytes,
                                       std::uint8_t       scan_kind,
                                       std::uint64_t      ptr_mask,
                                       std::uint64_t      scan_aux,
                                       dct8_trace_fn      trace_fn) noexcept;
bool          simd_scan_dirty_mature_block(const MarkContext& ctx, BlockMeta* m) noexcept;
std::uint8_t  simd_has_dirty_cards(const std::uint8_t* block_cards) noexcept;
void          simd_clear_block_cards(std::uint8_t* block_cards) noexcept;
std::uint16_t simd_sweep_block(BlockMeta* m, bool run_finalizers) noexcept;
const char*   simd_target_name() noexcept;

// Fork hooks on heap (`heap.cpp` <- `va_pool.cpp`)
void heap_atfork_child(dct8_heap* heap) noexcept;

} // namespace dct8::detail
