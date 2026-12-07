// SPDX-License-Identifier: MIT
// Mirror-Model Differential Oracle #6 for DCT8 1.0 (Layers 0, 1, and 2).
// Runs seeded random mixed sequences simultaneously on DCT8 and a std::map ground-truth model,
// asserting byte-exact live payloads, 0 premature sweeps, 0 leaks, exact manual_live_bytes == 0,
// and 0 errors under Release -Werror, ASan+UBSan, and TSan.
#include "dct8/dct8.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <thread>
#include <utility>
#include <vector>

namespace {

// Deterministic SplitMix64 PRNG
struct SplitMix64 {
    std::uint64_t state;

    explicit constexpr SplitMix64(std::uint64_t seed) noexcept : state(seed) {}

    std::uint64_t next() noexcept {
        std::uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z               = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
        z               = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31U);
    }

    std::size_t next_range(std::size_t bound) noexcept {
        return static_cast<std::size_t>(next() % static_cast<std::uint64_t>(bound));
    }
};

void fill_pattern_bytes(std::uint8_t* dst, std::size_t len, std::uint64_t seed) noexcept {
    SplitMix64  rng(seed);
    std::size_t off = 0;
    while (off + 8U <= len) {
        const std::uint64_t w = rng.next();
        std::memcpy(dst + off, &w, 8U);
        off += 8U;
    }
    if (off < len) {
        const std::uint64_t w = rng.next();
        std::memcpy(dst + off, &w, len - off);
    }
}

void* jit_hotbin_alloc(dct8_thread_hot* tls, dct8_type_handle h) noexcept {
    dct8_bump_bin&       bin  = tls->bins[h.hot_bin];
    const std::uintptr_t p    = bin.cursor;
    const std::uintptr_t next = p + h.stride_bytes;
    if (p != 0U && next <= bin.limit) {
        __atomic_store_n(&bin.cursor, next, __ATOMIC_RELAXED);
        return reinterpret_cast<void*>(p);
    }
    return ::dct8_alloc_slow(tls, h.type_id);
}

// ============================================================================
// Oracle 1: Layer-2 C++20 Mirror-Model Graph, make<Union>, new T, Finalizers,
//           >32 Roots, Tier-2 320B..8KiB, 5 MiB kLargeSpan, Straddling 512B
//           Old->Young Writes (generational card-table > 8 mature blocks + full mode),
//           and Nested lexical_scope
// ============================================================================
struct ExternalRawObj {
    std::uint64_t magic;
    std::uint64_t tag;
};

struct OracleFinalizerRegistry {
    std::mutex               mtx;
    std::map<std::uint64_t, int> dtor_counts;

    void record(std::uint64_t id) {
        std::lock_guard<std::mutex> lk(mtx);
        ++dtor_counts[id];
    }

    int count_for(std::uint64_t id) {
        std::lock_guard<std::mutex> lk(mtx);
        auto                        it = dtor_counts.find(id);
        return (it != dtor_counts.end()) ? it->second : 0;
    }

    std::size_t total_destroyed() {
        std::lock_guard<std::mutex> lk(mtx);
        std::size_t                 sum = 0;
        for (const auto& [k, v] : dtor_counts) {
            assert(v == 1 && "Finalizer must execute at most once per object");
            sum += static_cast<std::size_t>(v);
        }
        return sum;
    }
};

struct OracleFinObj {
    std::uint64_t            id;
    std::uint8_t             payload[24];
    OracleFinalizerRegistry* reg;

    OracleFinObj(std::uint64_t oid, const std::array<std::uint8_t, 24>& bytes, OracleFinalizerRegistry* r)
        : id(oid), reg(r) {
        std::memcpy(payload, bytes.data(), sizeof(payload));
    }

    ~OracleFinObj() {
        if (reg) reg->record(id);
    }
};

struct OracleGraphNode;

union OracleUnionSlot {
    std::uint64_t    scalar;
    OracleGraphNode* ptr;
};
static_assert(std::is_union_v<OracleUnionSlot> && std::is_standard_layout_v<OracleUnionSlot>);

struct OracleUnionBox {
    std::uint64_t   id;
    std::uint64_t   has_ptr; // 1 => slot.ptr is live, 0 => slot.scalar is active
    OracleUnionSlot slot;
    std::uint8_t    payload[16];
};
static_assert(dct8::detail::type_has_any_ptr<OracleUnionBox>());

// 96-byte node: does NOT divide 512 B card size -> straddles 512 B card boundaries!
// Tail pointer `tail_edge` (`dct8::edge<OracleGraphNode>`) sits at offset +88 (auto card barrier!).
struct OracleGraphNode {
    std::uint64_t               id;        // +0
    std::uint8_t                body[40];  // +8..+47
    dct8::gc<OracleGraphNode>   left;      // +48
    dct8::gc<OracleUnionBox>    ubox;      // +56
    dct8::gc<OracleFinObj>      fin;       // +64
    ExternalRawObj*             raw_ext;   // +72 (allocated via `new ExternalRawObj`)
    dct8::vec<std::uint64_t>    blob;      // +80 (Tier-2 320B..8KiB or 5 MiB kLargeSpan)
    dct8::edge<OracleGraphNode> tail_edge; // +88 (straddles 512 B boundary with auto card barrier!)
};
static_assert(sizeof(OracleGraphNode) == 96);

struct ModelNode {
    std::uint64_t                 id = 0;
    std::array<std::uint8_t, 40>  body{};
    std::uint64_t                 left_id      = 0;
    std::uint64_t                 tail_edge_id = 0;
    std::uint64_t                 ubox_id      = 0;
    std::uint64_t                 fin_id       = 0;
    std::uint64_t                 ext_magic    = 0;
    std::uint64_t                 ext_tag      = 0;
    std::size_t                   blob_len     = 0;
    std::uint64_t                 blob_seed    = 0;
};

struct ModelUnion {
    std::uint64_t                id      = 0;
    bool                         has_ptr = false;
    std::uint64_t                scalar  = 0;
    std::uint64_t                ptr_id  = 0;
    std::array<std::uint8_t, 16> payload{};
};

struct ModelFin {
    std::uint64_t                id = 0;
    std::array<std::uint8_t, 24> payload{};
};

constexpr std::array<std::size_t, 8> TIER2_WORD_COUNTS = {
    40U, 56U, 80U, 112U, 160U, 256U, 512U, 1024U, // 320 B .. 8 KiB
};

void run_layer2_graph_oracle(dct8::collection_mode mode, std::uint64_t seed) {
    constexpr std::size_t ROOT_SLOTS        = 56; // > 32 inline roots -> exercises root_slabs_
    constexpr std::size_t MATURE_SEED_NODES = 3600; // 3600 * 96B = ~345 KiB => ~11 mature blocks (> 8!)
    constexpr std::size_t STEPS             = 420;
    constexpr std::size_t LARGE_WORDS       = (5ULL << 20) / sizeof(std::uint64_t); // 5 MiB kLargeSpan
    constexpr std::size_t LARGE_STRIDE      = 4096U; // sample every 32 KiB for fast byte-exact verification

    SplitMix64                           rng(seed);
    OracleFinalizerRegistry              fin_reg;
    std::vector<std::unique_ptr<ExternalRawObj>> ext_owner;
    std::map<std::uint64_t, ModelNode>   model_nodes;
    std::map<std::uint64_t, ModelUnion>  model_unions;
    std::map<std::uint64_t, ModelFin>    model_fins;
    std::array<std::uint64_t, ROOT_SLOTS> root_ids{};
    std::uint64_t                        next_id = 1;
    std::size_t                          total_fins_created = 0;

    auto verify_node = [&](auto&& self,
                           const OracleGraphNode* actual,
                           std::uint64_t          expected_id,
                           std::set<std::uint64_t>& visited) -> void {
        if (expected_id == 0U) {
            assert(actual == nullptr);
            return;
        }
        assert(actual != nullptr);
        assert(actual->id == expected_id);
        if (!visited.insert(expected_id).second) return;

        auto it = model_nodes.find(expected_id);
        assert(it != model_nodes.end());
        const ModelNode& mn = it->second;
        assert(std::memcmp(actual->body, mn.body.data(), mn.body.size()) == 0);

        if (mn.ext_magic != 0U) {
            assert(actual->raw_ext != nullptr);
            assert(dct8_in_managed_pool(actual->raw_ext) == 0U);
            assert(actual->raw_ext->magic == mn.ext_magic);
            assert(actual->raw_ext->tag == mn.ext_tag);
        } else {
            assert(actual->raw_ext == nullptr);
        }

        if (mn.fin_id != 0U) {
            assert(actual->fin.get() != nullptr);
            assert(actual->fin->id == mn.fin_id);
            const auto& mf = model_fins.at(mn.fin_id);
            assert(std::memcmp(actual->fin->payload, mf.payload.data(), mf.payload.size()) == 0);
            assert(fin_reg.count_for(mn.fin_id) == 0 && "Premature sweep of live finalized object!");
        } else {
            assert(actual->fin.get() == nullptr);
        }

        if (mn.blob_len > 0U) {
            assert(actual->blob.size() == mn.blob_len);
            if (mn.blob_len >= LARGE_WORDS) {
                for (std::size_t i = 0; i < mn.blob_len; i += LARGE_STRIDE) {
                    assert(actual->blob[i] == (mn.blob_seed ^ (i * 0x9E3779B9ULL)));
                }
                assert(actual->blob[mn.blob_len - 1U] == (mn.blob_seed ^ 0xCAFEBABEULL));
                assert(dct8_in_managed_pool(&actual->blob[0]) == 1U);
                assert(dct8_in_managed_pool(&actual->blob[(4ULL << 20) / sizeof(std::uint64_t)]) == 1U);
            } else {
                for (std::size_t i = 0; i < mn.blob_len; ++i) {
                    assert(actual->blob[i] == (mn.blob_seed ^ (i * 0x517CC1B727220A95ULL)));
                }
            }
        } else {
            assert(actual->blob.empty());
        }

        if (mn.ubox_id != 0U) {
            assert(actual->ubox.get() != nullptr);
            const auto& mu = model_unions.at(mn.ubox_id);
            assert(actual->ubox->id == mu.id);
            assert(std::memcmp(actual->ubox->payload, mu.payload.data(), mu.payload.size()) == 0);
            assert((actual->ubox->has_ptr != 0U) == mu.has_ptr);
            if (mu.has_ptr) {
                self(self, actual->ubox->slot.ptr, mu.ptr_id, visited);
            } else {
                assert(actual->ubox->slot.scalar == mu.scalar);
            }
        } else {
            assert(actual->ubox.get() == nullptr);
        }

        self(self, actual->left.get(), mn.left_id, visited);
        self(self, actual->tail_edge.get(), mn.tail_edge_id, visited);
    };

    {
        dct8::heap h({.collect_bytes = 384ULL << 10, .eden_bytes = 128ULL << 10, .mode = mode});
        std::array<dct8::root<OracleGraphNode>, ROOT_SLOTS> roots;

        auto make_node = [&](dct8::scope& s, bool with_blob, bool make_large, bool with_fin, bool with_ext)
            -> dct8::gc<OracleGraphNode> {
            const std::uint64_t id = next_id++;
            ModelNode           mn{};
            mn.id = id;
            fill_pattern_bytes(mn.body.data(), mn.body.size(), rng.next());

            auto node = s.make<OracleGraphNode>();
            node->id  = id;
            std::memcpy(node->body, mn.body.data(), mn.body.size());
            node->left      = nullptr;
            node->ubox      = nullptr;
            node->fin       = nullptr;
            node->raw_ext   = nullptr;
            node->tail_edge = nullptr;

            if (with_ext) {
                mn.ext_magic = rng.next() | 1ULL;
                mn.ext_tag   = rng.next();
                auto* raw    = new ExternalRawObj{mn.ext_magic, mn.ext_tag};
                ext_owner.emplace_back(raw);
                s.write(node, &OracleGraphNode::raw_ext, raw);
            }
            if (with_fin) {
                const std::uint64_t fid = next_id++;
                ModelFin            mf{};
                mf.id = fid;
                fill_pattern_bytes(mf.payload.data(), mf.payload.size(), rng.next());
                s.write(node, &OracleGraphNode::fin, s.make<OracleFinObj>(fid, mf.payload, &fin_reg));
                mn.fin_id       = fid;
                model_fins[fid] = mf;
                ++total_fins_created;
            }
            if (make_large) {
                mn.blob_len  = LARGE_WORDS;
                mn.blob_seed = rng.next();
                auto v       = dct8::vec<std::uint64_t>::with_size(s, LARGE_WORDS);
                for (std::size_t i = 0; i < LARGE_WORDS; i += LARGE_STRIDE) {
                    v[i] = mn.blob_seed ^ (i * 0x9E3779B9ULL);
                }
                v[LARGE_WORDS - 1U] = mn.blob_seed ^ 0xCAFEBABEULL;
                s.write(node, &OracleGraphNode::blob, std::move(v));
            } else if (with_blob) {
                const std::size_t wc = TIER2_WORD_COUNTS[rng.next_range(TIER2_WORD_COUNTS.size())];
                mn.blob_len          = wc;
                mn.blob_seed         = rng.next();
                auto v               = dct8::vec<std::uint64_t>::with_size(s, wc);
                for (std::size_t i = 0; i < wc; ++i) {
                    v[i] = mn.blob_seed ^ (i * 0x517CC1B727220A95ULL);
                }
                s.write(node, &OracleGraphNode::blob, std::move(v));
            }
            model_nodes[id] = mn;
            return node;
        };

        // Phase A: Seed mature generation (> 8 blocks = ~11 blocks) distributed across > 32 roots!
        h.run([&](dct8::scope& s) {
            std::vector<dct8::gc<OracleGraphNode>> chain_heads(ROOT_SLOTS);
            for (std::size_t r = 0; r < ROOT_SLOTS; ++r) {
                auto head        = make_node(s, /*with_blob=*/(r % 4U == 0U), /*make_large=*/(r == 0U),
                                             /*with_fin=*/(r % 3U == 0U), /*with_ext=*/(r % 5U == 0U));
                chain_heads[r]   = head;
                roots[r]         = s.pin(head);
                root_ids[r]      = head->id;
            }
            // Grow > 8 mature blocks of 96 B nodes anchored by the 56 roots
            for (std::size_t i = 0; i < MATURE_SEED_NODES; ++i) {
                const std::size_t r   = i % ROOT_SLOTS;
                auto              cur = make_node(s, /*with_blob=*/false, /*make_large=*/false,
                                                  /*with_fin=*/(i % 29U == 0U), /*with_ext=*/false);
                auto              par = chain_heads[r];
                s.write(par, &OracleGraphNode::left, cur);
                model_nodes[par->id].left_id = cur->id;
                chain_heads[r]        = cur;
            }
        });
        // Major GC promotes mature blocks with clean cards under generational mode!
        h.collect();

        // Phase B: Seeded random mutations (old->young straddling tail_edge, make<Union>,
        //          Tier-2 blobs, nested lexical_scope, >32 root churn, & GC cycles!)
        h.run([&](dct8::scope& s) {
            for (std::size_t step = 0; step < STEPS; ++step) {
                const std::size_t op = rng.next_range(7U);
                const std::size_t r  = rng.next_range(ROOT_SLOTS);

                if (op == 0U || op == 1U) {
                    // Old->young straddling tail_edge write into a mature root node!
                    auto child = make_node(s, /*with_blob=*/(step % 3U == 0U), /*make_large=*/false,
                                           /*with_fin=*/(step % 4U == 0U), /*with_ext=*/(step % 7U == 0U));
                    if (roots[r]) {
                        OracleGraphNode* target = roots[r].get();
                        // Walk 0..2 hops into mature chain to hit varied 512 B card offsets
                        for (std::size_t hop = 0; hop < (step & 3U) && target->left; ++hop) {
                            target = target->left.get();
                        }
                        // Automatic card barrier via dct8::edge<OracleGraphNode> operator=!
                        target->tail_edge = child;
                        model_nodes[target->id].tail_edge_id = child->id;
                    }
                } else if (op == 2U) {
                    // Allocate / mutate make<OracleUnionBox> flipping scalar <-> live young pointer!
                    if (roots[r]) {
                        const std::uint64_t uid = next_id++;
                        ModelUnion          mu{};
                        mu.id = uid;
                        fill_pattern_bytes(mu.payload.data(), mu.payload.size(), rng.next());
                        auto ub = s.make<OracleUnionBox>();
                        ub->id  = uid;
                        std::memcpy(ub->payload, mu.payload.data(), mu.payload.size());
                        if ((step & 1U) == 0U) {
                            auto target      = make_node(s, false, false, true, false);
                            ub->has_ptr      = 1U;
                            ub->slot.ptr     = target.get();
                            mu.has_ptr       = true;
                            mu.ptr_id        = target->id;
                        } else {
                            const std::uint64_t sc = rng.next();
                            ub->has_ptr            = 0U;
                            ub->slot.scalar        = sc;
                            mu.has_ptr             = false;
                            mu.scalar              = sc;
                        }
                        model_unions[uid]                  = mu;
                        s.write(roots[r], &OracleGraphNode::ubox, ub);
                        model_nodes[roots[r]->id].ubox_id  = uid;
                    }
                } else if (op == 3U) {
                    // Replace a persistent root slot (>32 root table churn!)
                    if (r != 0U) { // Keep root 0's 5 MiB kLargeSpan alive across mutations
                        auto replacement = make_node(s, /*with_blob=*/true, /*make_large=*/false,
                                                     /*with_fin=*/true, /*with_ext=*/true);
                        roots[r].reset(replacement);
                        root_ids[r] = replacement->id;
                    }
                } else if (op == 4U) {
                    // Unreachable garbage burst to force Minor/Major GC + Eden turnover
                    for (int g = 0; g < 600; ++g) {
                        auto junk = s.make<OracleGraphNode>();
                        junk->id  = static_cast<std::uint64_t>(g);
                        std::memset(junk->body, static_cast<int>(g & 0xFF), sizeof(junk->body));
                    }
                } else if (op == 5U) {
                    // Interleaved 3-level nested lexical_scope (with >4 MiB overflow on inner!)
                    dct8::lexical_scope l0;
                    auto                a0 = l0.alloc_array<std::uint64_t>(128U);
                    assert(dct8::lexical_arena::in_cage(a0.data()));
                    const std::uint64_t s0 = rng.next();
                    for (std::size_t i = 0; i < a0.size(); ++i) a0[i] = s0 ^ i;
                    {
                        dct8::lexical_scope l1;
                        auto                a1 = l1.alloc_array<std::uint64_t>(256U);
                        assert(dct8::lexical_arena::in_cage(a1.data()));
                        const std::uint64_t s1 = rng.next();
                        for (std::size_t i = 0; i < a1.size(); ++i) a1[i] = s1 ^ (i * 3U);
                        {
                            dct8::lexical_scope l2;
                            auto* ov = static_cast<std::uint64_t*>(l2.alloc(4600ULL << 10)); // >4 MiB overflow
                            assert(ov != nullptr && !dct8::lexical_arena::in_cage(ov));
                            ov[0]      = s1 ^ 0x1234ULL;
                            ov[500000] = s1 ^ 0x5678ULL;
                            assert(ov[0] == (s1 ^ 0x1234ULL) && ov[500000] == (s1 ^ 0x5678ULL));
                        }
                        for (std::size_t i = 0; i < a1.size(); ++i) assert(a1[i] == (s1 ^ (i * 3U)));
                    }
                    for (std::size_t i = 0; i < a0.size(); ++i) assert(a0[i] == (s0 ^ i));
                } else {
                    // Untyped conservative allocation via dct8::allocator<std::uint64_t>
                    std::vector<std::uint64_t, dct8::allocator<std::uint64_t>> tv{
                        dct8::allocator<std::uint64_t>(s)};
                    tv.resize(200U);
                    const std::uint64_t sv = rng.next();
                    for (std::size_t i = 0; i < tv.size(); ++i) tv[i] = sv + i;
                    assert(tv[199] == sv + 199U);
                }

                if ((step % 70U) == 69U) {
                    // Mirror-model verification across all 56 roots!
                    std::set<std::uint64_t> visited;
                    for (std::size_t ri = 0; ri < ROOT_SLOTS; ++ri) {
                        verify_node(verify_node, roots[ri].get(), root_ids[ri], visited);
                    }
                }
            }
        });

        // Explicit Major GC then final byte-exact verification of all reachable nodes!
        h.collect();
        {
            std::set<std::uint64_t> visited;
            for (std::size_t ri = 0; ri < ROOT_SLOTS; ++ri) {
                verify_node(verify_node, roots[ri].get(), root_ids[ri], visited);
            }
        }
        assert(h.stats().collections >= 2U);

        // Release all roots -> Major GC -> heap destroy: every finalized object must run ~T() once!
        for (auto& rt : roots) rt.reset();
        h.collect();
    }
    assert(fin_reg.total_destroyed() == total_fins_created && "Leak or double-finalize detected!");
}

// Dedicated signal-free generational >8-mature-block Minor GC mirror-model (no mature finalizers so Minor GC fires!)
void run_generational_minor_gc_oracle(std::uint64_t seed) {
    constexpr std::size_t ROOT_SLOTS        = 48; // > 32 inline roots
    constexpr std::size_t MATURE_SEED_NODES = 3600; // ~11 mature 96B blocks
    constexpr std::size_t ROUNDS            = 40;

    SplitMix64                         rng(seed);
    std::map<std::uint64_t, ModelNode> model_nodes;
    std::array<std::uint64_t, ROOT_SLOTS> root_ids{};
    std::uint64_t                      next_id = 1;

    dct8::heap h({.collect_bytes = 256ULL << 10,
                  .eden_bytes    = 96ULL << 10,
                  .mode          = dct8::collection_mode::generational});
    std::array<dct8::root<OracleGraphNode>, ROOT_SLOTS> roots;

    auto make_plain = [&](dct8::scope& s) -> dct8::gc<OracleGraphNode> {
        const std::uint64_t id = next_id++;
        ModelNode           mn{};
        mn.id = id;
        fill_pattern_bytes(mn.body.data(), mn.body.size(), rng.next());
        auto n = s.make<OracleGraphNode>();
        n->id  = id;
        std::memcpy(n->body, mn.body.data(), mn.body.size());
        model_nodes[id] = mn;
        return n;
    };

    h.run([&](dct8::scope& s) {
        std::vector<dct8::gc<OracleGraphNode>> tails(ROOT_SLOTS);
        for (std::size_t r = 0; r < ROOT_SLOTS; ++r) {
            auto head   = make_plain(s);
            tails[r]    = head;
            roots[r]    = s.pin(head);
            root_ids[r] = head->id;
        }
        for (std::size_t i = 0; i < MATURE_SEED_NODES; ++i) {
            const std::size_t r   = i % ROOT_SLOTS;
            auto              cur = make_plain(s);
            s.write(tails[r], &OracleGraphNode::left, cur);
            model_nodes[tails[r]->id].left_id = cur->id;
            tails[r]              = cur;
        }
    });
    h.collect(); // Promotes ~11 mature 96B blocks with clean cards!

    h.run([&](dct8::scope& s) {
        for (std::size_t round = 0; round < ROUNDS; ++round) {
            // Write young children into straddling tail_edge (+88) across multiple mature blocks!
            for (std::size_t k = 0; k < 8U; ++k) {
                const std::size_t r = rng.next_range(ROOT_SLOTS);
                OracleGraphNode*  t = roots[r].get();
                for (std::size_t hop = 0; hop < rng.next_range(6U) && t->left; ++hop) {
                    t = t->left.get();
                }
                auto young = make_plain(s);
                if ((k & 1U) == 0U) {
                    // Direct edge<T>::operator=(gc<T>)
                    t->tail_edge = young;
                } else {
                    // Explicit copy-assignment edge<T>::operator=(const edge<T>&)
                    dct8::edge<OracleGraphNode> stack_edge(young);
                    t->tail_edge = stack_edge;
                }
                model_nodes[t->id].tail_edge_id = young->id;
            }
            // Churn > 256 KiB of young garbage per round to force real Minor GCs!
            for (int g = 0; g < 4000; ++g) {
                auto junk = s.make<OracleGraphNode>();
                junk->id  = static_cast<std::uint64_t>(g);
            }
        }
    });

    assert(h.stats().minor_collections >= 2U);

    // Byte-exact verification of all mature & young straddling nodes!
    std::set<std::uint64_t> visited;
    auto verify_plain = [&](auto&& self, const OracleGraphNode* actual, std::uint64_t exp_id) -> void {
        if (exp_id == 0U) {
            assert(actual == nullptr);
            return;
        }
        assert(actual != nullptr && actual->id == exp_id);
        if (!visited.insert(exp_id).second) return;
        const auto& mn = model_nodes.at(exp_id);
        assert(std::memcmp(actual->body, mn.body.data(), mn.body.size()) == 0);
        self(self, actual->left.get(), mn.left_id);
        self(self, actual->tail_edge.get(), mn.tail_edge_id);
    };
    for (std::size_t r = 0; r < ROOT_SLOTS; ++r) {
        verify_plain(verify_plain, roots[r].get(), root_ids[r]);
    }
    for (auto& rt : roots) rt.reset();
    h.collect();
}

// ============================================================================
// Oracle 2: Layer-1 CARD_TABLE + 2-Bit SWAR TAGGED_SLOTS (All 4 ptr_tag Values
//           0/1/2/3 + Pure-Scalar Skip + 512B Card Straddling) + 5 MiB kLargeSpan
// ============================================================================
// 96-byte straddling tagged object: tags at +8, 10 slots at +16..+95!
// 512 % 96 == 32 => slots[8..9] frequently straddle a 512 B card boundary from object head!
struct StraddleTagged96 {
    std::uint64_t id;        // +0
    std::uint64_t tags;      // +8 (2 bits/slot for 10 slots)
    std::uint64_t slots[10]; // +16..+95
};
static_assert(sizeof(StraddleTagged96) == 96);

struct TaggedLeaf32 {
    std::uint64_t id;
    std::uint8_t  bytes[24];
};
static_assert(sizeof(TaggedLeaf32) == 32);

struct LargeRangeArray {
    std::uint64_t count;
    std::uint64_t pad;
    void*         items[1];
};

struct CardOracleWalkerCtx {
    std::vector<StraddleTagged96*>* parents;
    LargeRangeArray*                large_arr;
};

void card_oracle_walker(void* ctx, dct8_mark_fn mark, void* mark_ctx) {
    const auto* w = static_cast<const CardOracleWalkerCtx*>(ctx);
    for (StraddleTagged96* p : *w->parents) {
        if (p) mark(mark_ctx, p);
    }
    if (w->large_arr) mark(mark_ctx, w->large_arr);
}

std::atomic<std::uint64_t> g_oracle_lazy_fin_calls{0};
void oracle_lazy_fin(void*) {
    g_oracle_lazy_fin_calls.fetch_add(1U, std::memory_order_relaxed);
}

void run_card_table_swar_oracle(std::uint64_t seed) {
    SplitMix64 rng(seed);

    // Exercise ALL 4 possible 2-bit ptr_tag encodings (0, 1, 2, 3)!
    for (std::uint8_t ptr_tag = 0U; ptr_tag < 4U; ++ptr_tag) {
        const std::uint8_t scalar_tag = static_cast<std::uint8_t>((ptr_tag + 1U) & 3U);
        const std::uint8_t decoy_tag  = static_cast<std::uint8_t>((ptr_tag + 2U) & 3U);

        g_oracle_lazy_fin_calls.store(0U, std::memory_order_relaxed);

        dct8_heap_config cfg{};
        cfg.collect_bytes = 192ULL << 10;
        cfg.eden_bytes    = 64ULL << 10;
        cfg.barrier_mode  = DCT8_BARRIER_CARD_TABLE;
        dct8_heap_t* heap = ::dct8_heap_create(&cfg);
        assert(heap != nullptr);

        dct8_type_meta tm_parent{};
        tm_parent.byte_size                 = sizeof(StraddleTagged96);
        tm_parent.align                     = 8;
        tm_parent.reclaim_mode              = DCT8_RECLAIM_TRACED;
        tm_parent.scan_kind                 = DCT8_SCAN_TAGGED_SLOTS;
        tm_parent.flags                     = DCT8_TYPE_HOT_BIN;
        tm_parent.scan.tagged.tag_offset    = offsetof(StraddleTagged96, tags);
        tm_parent.scan.tagged.slots_offset  = offsetof(StraddleTagged96, slots);
        tm_parent.scan.tagged.bits_per_slot = 2;
        tm_parent.scan.tagged.ptr_tag       = ptr_tag;
        tm_parent.scan.tagged.max_slots     = 10;
        const dct8_type_handle h_parent     = ::dct8_register_type(heap, &tm_parent);
        assert(h_parent.type_id != DCT8_INVALID_TYPE);

        dct8_type_meta tm_leaf{};
        tm_leaf.byte_size    = sizeof(TaggedLeaf32);
        tm_leaf.align        = 8;
        tm_leaf.reclaim_mode = DCT8_RECLAIM_TRACED_LAZY_FIN;
        tm_leaf.scan_kind    = DCT8_SCAN_POINTER_FREE;
        tm_leaf.flags        = DCT8_TYPE_HOT_BIN;
        tm_leaf.finalize_fn  = &oracle_lazy_fin;
        const dct8_type_handle h_leaf = ::dct8_register_type(heap, &tm_leaf);
        assert(h_leaf.type_id != DCT8_INVALID_TYPE);

        dct8_type_meta tm_large{};
        tm_large.byte_size               = 0;
        tm_large.align                   = 16;
        tm_large.reclaim_mode            = DCT8_RECLAIM_TRACED;
        tm_large.scan_kind               = DCT8_SCAN_CONTIGUOUS_RANGE;
        tm_large.scan.range.start_offset = 16;
        tm_large.scan.range.count_offset = 0;
        tm_large.scan.range.count_bytes  = 8;
        const dct8_type_handle h_large   = ::dct8_register_type(heap, &tm_large);
        assert(h_large.type_id != DCT8_INVALID_TYPE);

        constexpr std::size_t NUM_PARENTS   = 180;
        constexpr std::size_t LARGE_SLOTS   = (5ULL << 20) / sizeof(void*);
        constexpr std::size_t DEEP_SLOT_IDX = (4500ULL << 10) / sizeof(void*);
        static_assert(DEEP_SLOT_IDX < LARGE_SLOTS);

        struct ParentModel {
            std::uint64_t                     id = 0;
            std::uint64_t                     tags = 0;
            std::array<bool, 10>              is_ptr{};
            std::array<std::uint64_t, 10>     raw_vals{};
            std::array<std::uint64_t, 10>     leaf_ids{};
        };

        std::vector<StraddleTagged96*>                    parents(NUM_PARENTS, nullptr);
        std::map<std::uint64_t, ParentModel>              p_model;
        std::map<std::uint64_t, std::array<std::uint8_t, 24>> leaf_model;
        std::uint64_t                                     next_oid = 1;
        std::uint64_t                                     deep_leaf_id = 0;

        dct8_thread_hot* tls = ::dct8_tls_hot();
        std::uint64_t    tok = ::dct8_thread_attach(heap, 0);

        auto alloc_leaf = [&]() -> TaggedLeaf32* {
            const std::uint64_t           lid = next_oid++;
            std::array<std::uint8_t, 24>  bytes{};
            fill_pattern_bytes(bytes.data(), bytes.size(), rng.next());
            auto* l = static_cast<TaggedLeaf32*>(jit_hotbin_alloc(tls, h_leaf));
            assert(l != nullptr);
            l->id = lid;
            std::memcpy(l->bytes, bytes.data(), bytes.size());
            leaf_model[lid] = bytes;
            return l;
        };

        auto* large_arr = static_cast<LargeRangeArray*>(
            ::dct8_alloc_bytes(tls, h_large.type_id, 16U + LARGE_SLOTS * sizeof(void*), 16U));
        assert(large_arr != nullptr);
        large_arr->count = LARGE_SLOTS;
        large_arr->pad   = 0;
        std::memset(large_arr->items, 0, LARGE_SLOTS * sizeof(void*));

        // Build all parents: half pure-scalar (exercises 3-cycle SWAR skip!), half mixed tagged!
        for (std::size_t i = 0; i < NUM_PARENTS; ++i) {
            auto* p = static_cast<StraddleTagged96*>(jit_hotbin_alloc(tls, h_parent));
            assert(p != nullptr);
            ParentModel pm{};
            pm.id = next_oid++;
            p->id = pm.id;

            // Fill upper unused tag bits [20..63] with ptr_tag to prove valid_lanes_mask clamps strictly to max_slots=10!
            std::uint64_t tags = 0ULL;
            for (std::size_t s = 10U; s < 32U; ++s) {
                tags |= (static_cast<std::uint64_t>(ptr_tag) << (s * 2U));
            }
            const bool pure_scalar = ((i & 1U) == 0U);
            for (std::size_t s = 0U; s < 10U; ++s) {
                if (!pure_scalar && (s == 0U || s == 5U || s == 9U)) {
                    TaggedLeaf32* lf = alloc_leaf();
                    tags |= (static_cast<std::uint64_t>(ptr_tag) << (s * 2U));
                    p->slots[s]   = reinterpret_cast<std::uintptr_t>(lf);
                    pm.is_ptr[s]  = true;
                    pm.leaf_ids[s] = lf->id;
                } else {
                    const std::uint8_t st = ((s & 1U) == 0U) ? scalar_tag : decoy_tag;
                    tags |= (static_cast<std::uint64_t>(st) << (s * 2U));
                    const std::uint64_t val = rng.next();
                    p->slots[s]    = val;
                    pm.is_ptr[s]   = false;
                    pm.raw_vals[s] = val;
                }
            }
            p->tags          = tags;
            pm.tags          = tags;
            parents[i]       = p;
            p_model[pm.id]   = pm;
        }

        CardOracleWalkerCtx wctx{&parents, large_arr};
        const std::uint32_t wid = ::dct8_add_root_walker(heap, &card_oracle_walker, &wctx);
        ::dct8_thread_detach(tok);

        // Major GC promotes parents & large_arr to kWpMatureClean and zeroes all cards!
        ::dct8_heap_collect(heap);

        // Re-attach and mutate straddling tail slots[9] (card k+1) + deep kLargeSpan slot (+4.5 MiB)
        // with young children while marking ONLY object head via dct8_write_barrier_unchecked!
        tok = ::dct8_thread_attach(heap, 0);
        for (std::size_t step = 0; step < 300U; ++step) {
            const std::size_t idx = rng.next_range(NUM_PARENTS);
            StraddleTagged96* p   = parents[idx];
            ParentModel&      pm  = p_model[p->id];

            // Mutate tail slot 9 (often in card k+1 across 512 B boundary!)
            TaggedLeaf32* young_tail = alloc_leaf();
            pm.tags                  = (pm.tags & ~(3ULL << 18U)) | (static_cast<std::uint64_t>(ptr_tag) << 18U);
            p->tags                  = pm.tags;
            p->slots[9]              = reinterpret_cast<std::uintptr_t>(young_tail);
            pm.is_ptr[9]             = true;
            pm.leaf_ids[9]           = young_tail->id;

            // Put decoy heap address into scalar slot 4 (must NOT crash or corrupt!)
            p->slots[4]    = reinterpret_cast<std::uintptr_t>(young_tail);
            pm.raw_vals[4] = p->slots[4];

            if ((step & 3U) == 0U) {
                ::dct8_write_barrier(tls, p);
            } else {
                ::dct8_write_barrier_unchecked(p);
            }

            if (step == 100U || step == 220U) {
                TaggedLeaf32* deep_leaf       = alloc_leaf();
                large_arr->items[DEEP_SLOT_IDX] = deep_leaf;
                deep_leaf_id                  = deep_leaf->id;
                ::dct8_write_barrier_unchecked(large_arr);
            }

            // Churn garbage to trigger Minor GCs!
            for (int g = 0; g < 160; ++g) {
                auto* junk = static_cast<TaggedLeaf32*>(jit_hotbin_alloc(tls, h_leaf));
                junk->id   = static_cast<std::uint64_t>(g);
            }
        }
        ::dct8_thread_detach(tok);

        dct8_heap_stats st{};
        ::dct8_heap_stats_read(heap, &st);
        assert(st.minor_collections >= 1U);
        // Unlatched TRACED_LAZY_FIN must have run ZERO finalizers!
        assert(g_oracle_lazy_fin_calls.load(std::memory_order_relaxed) == 0U);

        // Verify byte-exact survival of ALL parents, ALL straddling young children, AND deep kLargeSpan child!
        for (std::size_t i = 0; i < NUM_PARENTS; ++i) {
            const StraddleTagged96* p  = parents[i];
            const ParentModel&      pm = p_model.at(p->id);
            assert(p->tags == pm.tags);
            for (std::size_t s = 0U; s < 10U; ++s) {
                if (pm.is_ptr[s]) {
                    const auto* lf = reinterpret_cast<const TaggedLeaf32*>(p->slots[s]);
                    assert(lf != nullptr && lf->id == pm.leaf_ids[s]);
                    const auto& exp_bytes = leaf_model.at(pm.leaf_ids[s]);
                    assert(std::memcmp(lf->bytes, exp_bytes.data(), exp_bytes.size()) == 0);
                } else {
                    assert(p->slots[s] == pm.raw_vals[s]);
                }
            }
        }
        assert(deep_leaf_id != 0U);
        const auto* deep_got = static_cast<const TaggedLeaf32*>(large_arr->items[DEEP_SLOT_IDX]);
        assert(deep_got != nullptr && deep_got->id == deep_leaf_id);
        assert(std::memcmp(deep_got->bytes, leaf_model.at(deep_leaf_id).data(), 24U) == 0);

        ::dct8_remove_root_walker(heap, wid);
        ::dct8_heap_destroy(heap);
    }
}

// ============================================================================
// Oracle 3: MANUAL 16B..128B + Tier-2 + Tier-3 + 5 MiB kLargeSpan
//           Same-Thread + Cross-Thread dct8_manual_free + Orphan Reclaim
// ============================================================================
void run_manual_mirror_oracle(std::uint64_t seed) {
    constexpr std::array<std::uint32_t, 8> HOT_SIZES  = {16, 32, 48, 64, 80, 96, 112, 128};
    constexpr std::size_t                  BLOCK_MASK = (std::size_t{1} << 15U) - 1U;
    SplitMix64                             rng(seed);

    // (a) Single-thread exact mirror-model across all 8 hot bins + Tier-2 + Tier-3 + 5 MiB kLargeSpan
    {
        dct8_heap_t* heap = ::dct8_heap_create(nullptr);
        assert(heap != nullptr);

        std::array<dct8_type_handle, 8> hot_h{};
        for (std::size_t i = 0; i < HOT_SIZES.size(); ++i) {
            dct8_type_meta tm{};
            tm.byte_size    = HOT_SIZES[i];
            tm.align        = 8;
            tm.reclaim_mode = DCT8_RECLAIM_MANUAL;
            tm.scan_kind    = DCT8_SCAN_POINTER_FREE;
            tm.flags        = DCT8_TYPE_HOT_BIN;
            hot_h[i]        = ::dct8_register_type(heap, &tm);
            assert(hot_h[i].type_id != DCT8_INVALID_TYPE);
            assert(hot_h[i].stride_bytes == HOT_SIZES[i]);
        }

        dct8_type_meta tm_var{};
        tm_var.byte_size    = 0;
        tm_var.align        = 16;
        tm_var.reclaim_mode = DCT8_RECLAIM_MANUAL;
        tm_var.scan_kind    = DCT8_SCAN_POINTER_FREE;
        const auto h_var    = ::dct8_register_type(heap, &tm_var);
        assert(h_var.type_id != DCT8_INVALID_TYPE);

        struct ManualEntry {
            std::size_t               stride_bytes = 0;
            std::size_t               payload_bytes = 0;
            std::vector<std::uint8_t> expected;
            bool                      is_hot_stride = false;
        };
        std::map<void*, ManualEntry> model;
        std::uint64_t                expected_live_bytes = 0;

        dct8_thread_hot* tls = ::dct8_tls_hot();
        std::uint64_t    tok = ::dct8_thread_attach(heap, 0);

        constexpr std::size_t OPS = 6000;
        for (std::size_t step = 0; step < OPS; ++step) {
            const std::size_t action = rng.next_range(10U);
            if (action < 5U || model.empty()) {
                // Allocate from one of 8 MANUAL hot bins (16B..128B)
                const std::size_t b   = rng.next_range(HOT_SIZES.size());
                void*             ptr = jit_hotbin_alloc(tls, hot_h[b]);
                assert(ptr != nullptr && ::dct8_in_managed_pool_hot(tls, ptr) == 1U);
                assert(model.find(ptr) == model.end() && "Duplicate live MANUAL pointer!");

                ManualEntry e{};
                e.stride_bytes  = HOT_SIZES[b];
                e.payload_bytes = HOT_SIZES[b];
                e.is_hot_stride = true;
                e.expected.resize(e.payload_bytes);
                fill_pattern_bytes(e.expected.data(), e.payload_bytes, rng.next());
                std::memcpy(ptr, e.expected.data(), e.payload_bytes);
                model.emplace(ptr, std::move(e));
                expected_live_bytes += HOT_SIZES[b];
            } else if (action == 5U) {
                // Allocate Tier-2 (320B..8KiB) or Tier-3 (64 KiB) MANUAL object
                constexpr std::array<std::size_t, 5> VAR_SIZES = {320U, 1024U, 4096U, 8192U, 65536U};
                const std::size_t                    sz        = VAR_SIZES[rng.next_range(VAR_SIZES.size())];
                void*                                ptr       = ::dct8_alloc_bytes(tls, h_var.type_id, sz, 16U);
                assert(ptr != nullptr && ::dct8_in_managed_pool(ptr) == 1U);
                assert(model.find(ptr) == model.end());

                ManualEntry e{};
                e.stride_bytes  = sz; // exact geometric class or exact Tier-3 eff_bytes
                e.payload_bytes = sz;
                e.expected.resize(sz);
                fill_pattern_bytes(e.expected.data(), sz, rng.next());
                std::memcpy(ptr, e.expected.data(), sz);
                model.emplace(ptr, std::move(e));
                expected_live_bytes += sz;
            } else if (action == 6U) {
                // Same-block burst free via dct8_manual_free (stressing block turnover & warm cache!)
                auto it = model.begin();
                std::advance(it, static_cast<std::ptrdiff_t>(rng.next_range(model.size())));
                if (it->second.is_hot_stride) {
                    const std::uintptr_t blk_base = reinterpret_cast<std::uintptr_t>(it->first) & ~BLOCK_MASK;
                    std::vector<void*>   same_blk;
                    for (auto cur = model.lower_bound(reinterpret_cast<void*>(blk_base));
                         cur != model.end()
                         && (reinterpret_cast<std::uintptr_t>(cur->first) & ~BLOCK_MASK) == blk_base;
                         ++cur) {
                        if (cur->second.is_hot_stride) same_blk.push_back(cur->first);
                    }
                    assert(!same_blk.empty());
                    const std::size_t to_free =
                        ((step & 1U) == 0U) ? same_blk.size() : std::max<std::size_t>(1U, same_blk.size() / 2U);
                    std::vector<void*> batch_ptrs;
                    batch_ptrs.reserve(to_free + 2U);
                    for (std::size_t k = 0; k < to_free; ++k) {
                        auto        mit = model.find(same_blk[k]);
                        const auto& me  = mit->second;
                        assert(std::memcmp(same_blk[k], me.expected.data(), me.payload_bytes) == 0);
                        expected_live_bytes -= me.stride_bytes;
                        model.erase(mit);
                        if ((step & 2U) == 0U) batch_ptrs.push_back(same_blk[k]);
                        else ::dct8_manual_free(same_blk[k]);
                    }
                    if (!batch_ptrs.empty()) {
                        batch_ptrs.push_back(nullptr);
                        ::dct8_manual_free_n(batch_ptrs.data(), batch_ptrs.size());
                    }
                }
            } else {
                // Single-object dct8_manual_free with byte-exact payload verification
                auto it = model.begin();
                std::advance(it, static_cast<std::ptrdiff_t>(rng.next_range(model.size())));
                assert(std::memcmp(it->first, it->second.expected.data(), it->second.payload_bytes) == 0);
                expected_live_bytes -= it->second.stride_bytes;
                void* p = it->first;
                model.erase(it);
                ::dct8_manual_free(p);
            }

            if ((step % 500U) == 499U) {
                dct8_heap_stats st{};
                ::dct8_heap_stats_read(heap, &st);
                assert(st.manual_live_bytes == expected_live_bytes);
            }
        }

        // Also test 5 MiB MANUAL kLargeSpan!
        {
            constexpr std::size_t BIG_SZ = 5ULL << 20;
            auto* big = static_cast<std::uint8_t*>(::dct8_alloc_bytes(tls, h_var.type_id, BIG_SZ, 16U));
            assert(big != nullptr && ::dct8_in_managed_pool(big) == 1U);
            assert(::dct8_in_managed_pool(big + (4ULL << 20) + 12345U) == 1U);
            big[0]                  = 0xA5U;
            big[(4ULL << 20) + 77U] = 0x5AU;
            big[BIG_SZ - 1U]        = 0x3CU;

            dct8_heap_stats st{};
            ::dct8_heap_stats_read(heap, &st);
            assert(st.manual_live_bytes == expected_live_bytes + BIG_SZ);

            // Free via continuation-chunk interior pointer!
            ::dct8_manual_free(big + (4ULL << 20) + 77U);
            ::dct8_heap_stats_read(heap, &st);
            assert(st.manual_live_bytes == expected_live_bytes);
        }

        // Free all remaining objects and assert manual_live_bytes == 0 BEFORE AND AFTER detach!
        for (const auto& [ptr, entry] : model) {
            assert(std::memcmp(ptr, entry.expected.data(), entry.payload_bytes) == 0);
            expected_live_bytes -= entry.stride_bytes;
            ::dct8_manual_free(ptr);
        }
        model.clear();
        assert(expected_live_bytes == 0U);

        dct8_heap_stats pre_detach{};
        ::dct8_heap_stats_read(heap, &pre_detach);
        assert(pre_detach.manual_live_bytes == 0U);

        ::dct8_thread_detach(tok);
        dct8_heap_stats post_detach{};
        ::dct8_heap_stats_read(heap, &post_detach);
        assert(post_detach.manual_live_bytes == 0U);
        ::dct8_heap_destroy(heap);
    }

    // (b) Cross-thread mixed same-thread + remote free + orphan reclaim!
    {
        dct8_heap_stats pre_orph{};
        ::dct8_heap_stats_read(nullptr, &pre_orph);

        struct RemoteItem {
            void*         ptr;
            std::uint32_t stride;
            std::uint64_t pattern;
        };
        std::vector<RemoteItem> orphan_items;
        std::vector<RemoteItem> live_remote_items;
        std::atomic<bool>       live_ready{false};
        std::atomic<bool>       remote_done{false};
        std::atomic<bool>       stop_stats{false};

        // Poll global orphaned manual bytes concurrently across threads (single-owner heaps are !Sync).
        std::thread stats_poller([&] {
            while (!stop_stats.load(std::memory_order_acquire)) {
                dct8_heap_stats st{};
                ::dct8_heap_stats_read(nullptr, &st);
                std::this_thread::yield();
            }
        });

        std::thread producer([&] {
            dct8_heap_t* heap = ::dct8_heap_create(nullptr);
            assert(heap != nullptr);
            std::array<dct8_type_handle, 8> hs{};
            for (std::size_t i = 0; i < HOT_SIZES.size(); ++i) {
                dct8_type_meta tm{};
                tm.byte_size    = HOT_SIZES[i];
                tm.align        = 8;
                tm.reclaim_mode = DCT8_RECLAIM_MANUAL;
                tm.scan_kind    = DCT8_SCAN_POINTER_FREE;
                tm.flags        = DCT8_TYPE_HOT_BIN;
                hs[i]           = ::dct8_register_type(heap, &tm);
            }

            dct8_thread_hot* tls = ::dct8_tls_hot();
            std::uint64_t    tok = ::dct8_thread_attach(heap, 0);

            std::vector<RemoteItem> local_free_list;
            SplitMix64              prng(seed ^ 0x11223344ULL);
            for (std::size_t i = 0; i < 4000U; ++i) {
                const std::size_t   b   = i % HOT_SIZES.size();
                const std::uint32_t sz  = HOT_SIZES[b];
                void*               p   = jit_hotbin_alloc(tls, hs[b]);
                const std::uint64_t pat = prng.next();
                auto*               w   = static_cast<std::uint64_t*>(p);
                w[0]                    = pat;
                w[(sz / 8U) - 1U]       = pat ^ 0xA5A55A5AULL;
                if ((i % 3U) == 0U) {
                    local_free_list.push_back({p, sz, pat});
                } else if ((i % 3U) == 1U) {
                    live_remote_items.push_back({p, sz, pat});
                } else {
                    orphan_items.push_back({p, sz, pat});
                }
            }
            live_ready.store(true, std::memory_order_release);

            // Free our local slice concurrently while consumer frees live_remote_items on the SAME blocks!
            for (const auto& item : local_free_list) {
                const auto* w = static_cast<const std::uint64_t*>(item.ptr);
                assert(w[0] == item.pattern);
                assert(w[(item.stride / 8U) - 1U] == (item.pattern ^ 0xA5A55A5AULL));
                ::dct8_manual_free(item.ptr);
            }
            while (!remote_done.load(std::memory_order_acquire)) std::this_thread::yield();

            ::dct8_thread_detach(tok);
            stop_stats.store(true, std::memory_order_release);
            stats_poller.join();

            // Verify exact remaining orphan bytes before destroying heap!
            std::uint64_t expected_orph = 0;
            for (const auto& item : orphan_items) expected_orph += item.stride;
            dct8_heap_stats pre_destroy{};
            ::dct8_heap_stats_read(heap, &pre_destroy);
            assert(pre_destroy.manual_live_bytes == expected_orph);

            // Destroy heap while orphan_items remain live!
            ::dct8_heap_destroy(heap);
        });

        std::thread live_consumer([&] {
            while (!live_ready.load(std::memory_order_acquire)) std::this_thread::yield();
            for (const auto& item : live_remote_items) {
                const auto* w = static_cast<const std::uint64_t*>(item.ptr);
                assert(w[0] == item.pattern);
                assert(w[(item.stride / 8U) - 1U] == (item.pattern ^ 0xA5A55A5AULL));
                ::dct8_manual_free(item.ptr);
            }
            remote_done.store(true, std::memory_order_release);
        });

        producer.join();
        live_consumer.join();

        // Free all orphaned objects concurrently across 4 threads (mixing dct8_manual_free & dct8_manual_free_n)!
        std::vector<std::thread> orphan_freers;
        for (int t = 0; t < 4; ++t) {
            orphan_freers.emplace_back([&, t] {
                std::vector<void*> batch_buf;
                for (std::size_t i = static_cast<std::size_t>(t); i < orphan_items.size(); i += 4U) {
                    const auto& item = orphan_items[i];
                    const auto* w    = static_cast<const std::uint64_t*>(item.ptr);
                    assert(w[0] == item.pattern);
                    assert(w[(item.stride / 8U) - 1U] == (item.pattern ^ 0xA5A55A5AULL));
                    if ((t & 1) == 0) {
                        ::dct8_manual_free(item.ptr);
                    } else {
                        batch_buf.push_back(item.ptr);
                        if (batch_buf.size() == 32U) {
                            ::dct8_manual_free_n(batch_buf.data(), batch_buf.size());
                            batch_buf.clear();
                        }
                    }
                }
                if (!batch_buf.empty()) ::dct8_manual_free_n(batch_buf.data(), batch_buf.size());
            });
        }
        for (auto& th : orphan_freers) th.join();

        dct8_heap_stats post_orph{};
        ::dct8_heap_stats_read(nullptr, &post_orph);
        assert(post_orph.manual_live_bytes == pre_orph.manual_live_bytes);
    }
}

// ============================================================================
// Oracle 4: 8-Thread Single-Owner Heaps + fast_reset + Cross-Thread parcel<T>/adopt
// ============================================================================
void run_8thread_concurrency_oracle(std::uint64_t seed) {
    constexpr int NUM_THREADS = 8;

    // (a) Ephemeral fast_reset storm: rapid single-thread attach/detach
    {
        dct8::heap h({.collect_bytes = 256ULL << 10, .eden_bytes = 128ULL << 10});
        for (int round = 0; round < 32; ++round) {
            const std::uint64_t got = h.run([&](dct8::scope& s) -> std::uint64_t {
                std::uint64_t acc = 0;
                for (int k = 0; k < 200; ++k) {
                    auto n = s.make<OracleGraphNode>();
                    n->id  = static_cast<std::uint64_t>(round * 1000 + k);
                    acc ^= n->id;
                }
                return acc;
            });
            std::uint64_t exp = 0;
            for (int k = 0; k < 200; ++k) exp ^= static_cast<std::uint64_t>(round * 1000 + k);
            assert(got == exp);
        }
    }

    // (b) 8 concurrent per-thread single-owner heaps + cross-thread parcel<T> drop & adopt!
    {
        OracleFinalizerRegistry    fin_reg;
        std::atomic<std::size_t>   total_fins{0};
        std::atomic<std::uint64_t> next_id{1};

        struct ParcelEnvelope {
            dct8::parcel<OracleGraphNode> parcel;
            std::uint64_t                 expected_id = 0;
            std::array<std::uint8_t, 40>  expected_body{};
            std::uint64_t                 expected_fin_id = 0;
            std::size_t                   expected_blob_len = 0;
        };
        std::mutex                  inbox_mtx;
        std::vector<ParcelEnvelope> inbox;

        std::vector<std::thread> workers;
        workers.reserve(NUM_THREADS);
        for (int t = 0; t < NUM_THREADS; ++t) {
            workers.emplace_back([&, t] {
                SplitMix64 rng(seed + static_cast<std::uint64_t>(t + 1) * 0x9E3779B97F4A7C15ULL);
                dct8::heap h({.collect_bytes = 256ULL << 10, .eden_bytes = 96ULL << 10});
                for (int iter = 0; iter < 18; ++iter) {
                    std::array<dct8::root<OracleGraphNode>, 6>             local_roots;
                    std::map<std::uint64_t, std::array<std::uint8_t, 40>> expected_bodies;
                    std::array<std::uint64_t, 6>                           expected_ids{};

                    h.run([&](dct8::scope& s) {
                        for (std::size_t r = 0; r < local_roots.size(); ++r) {
                            const std::uint64_t          id = next_id.fetch_add(1U, std::memory_order_relaxed);
                            std::array<std::uint8_t, 40> body{};
                            fill_pattern_bytes(body.data(), body.size(), rng.next());

                            auto n = s.make<OracleGraphNode>();
                            n->id  = id;
                            std::memcpy(n->body, body.data(), body.size());

                            const std::uint64_t          fid = next_id.fetch_add(1U, std::memory_order_relaxed);
                            std::array<std::uint8_t, 24> fbytes{};
                            fill_pattern_bytes(fbytes.data(), fbytes.size(), rng.next());
                            n->fin = s.make<OracleFinObj>(fid, fbytes, &fin_reg);
                            total_fins.fetch_add(1U, std::memory_order_relaxed);

                            const std::size_t wc = TIER2_WORD_COUNTS[rng.next_range(TIER2_WORD_COUNTS.size())];
                            auto              v  = dct8::vec<std::uint64_t>::filled(s, wc, id ^ 0x7777ULL);
                            n->blob              = std::move(v);

                            auto ub      = s.make<OracleUnionBox>();
                            ub->id       = id + 1000000ULL;
                            ub->has_ptr  = 1U;
                            ub->slot.ptr = n.get();
                            n->ubox      = ub;

                            local_roots[r]      = s.pin(n);
                            expected_ids[r]     = id;
                            expected_bodies[id] = body;
                        }

                        // Nested lexical_scope + garbage churn
                        {
                            dct8::lexical_scope ls;
                            auto                arr = ls.alloc_array<std::uint64_t>(64U);
                            for (std::size_t k = 0; k < arr.size(); ++k) arr[k] = k ^ static_cast<std::uint64_t>(t);
                            for (int g = 0; g < 180; ++g) {
                                auto junk = s.make<OracleGraphNode>();
                                junk->id  = static_cast<std::uint64_t>(g);
                            }
                            assert(arr[63] == (63U ^ static_cast<std::uint64_t>(t)));
                        }

                        if ((iter % 5) == 0) s.collect();

                        for (std::size_t r = 0; r < local_roots.size(); ++r) {
                            const OracleGraphNode* p = local_roots[r].get();
                            assert(p != nullptr && p->id == expected_ids[r]);
                            assert(std::memcmp(p->body, expected_bodies.at(p->id).data(), 40U) == 0);
                            assert(p->ubox && p->ubox->slot.ptr == p);
                            assert(!p->blob.empty() && p->blob[0] == (p->id ^ 0x7777ULL));
                            assert(p->fin && fin_reg.count_for(p->fin->id) == 0);
                        }
                    });

                    for (auto& rt : local_roots) rt.reset();

                    // Pack a cross-thread parcel (cyclic + Tier-2 vec + finalizer) for main thread to adopt/drop!
                    const std::uint64_t          pid  = next_id.fetch_add(1U, std::memory_order_relaxed);
                    const std::uint64_t          pfid = next_id.fetch_add(1U, std::memory_order_relaxed);
                    std::array<std::uint8_t, 40> pbody{};
                    fill_pattern_bytes(pbody.data(), pbody.size(), rng.next());
                    std::array<std::uint8_t, 24> pfbytes{};
                    fill_pattern_bytes(pfbytes.data(), pfbytes.size(), rng.next());
                    const std::size_t pwc = TIER2_WORD_COUNTS[rng.next_range(TIER2_WORD_COUNTS.size())];

                    auto parcel = dct8::pack([&](dct8::scope& ps) {
                        auto root = ps.make<OracleGraphNode>();
                        root->id  = pid;
                        std::memcpy(root->body, pbody.data(), pbody.size());
                        root->fin  = ps.make<OracleFinObj>(pfid, pfbytes, &fin_reg);
                        total_fins.fetch_add(1U, std::memory_order_relaxed);
                        root->blob      = dct8::vec<std::uint64_t>::filled(ps, pwc, pid ^ 0x5555ULL);
                        root->tail_edge = root; // self-cycle inside parcel!
                        return root;
                    });
                    {
                        std::lock_guard<std::mutex> lk(inbox_mtx);
                        inbox.push_back({std::move(parcel), pid, pbody, pfid, pwc});
                    }
                }
                h.collect();
            });
        }
        for (auto& th : workers) th.join();

        // Consumer thread adopts half of the parcels into a fresh heap and drops the other half directly!
        {
            dct8::heap                                 consumer_heap({.collect_bytes = 256ULL << 10});
            std::vector<dct8::root<OracleGraphNode>>   adopted_roots;
            std::vector<std::size_t>                   adopted_indices;

            consumer_heap.run([&](dct8::scope& cs) {
                for (std::size_t i = 0; i < inbox.size(); ++i) {
                    auto& env = inbox[i];
                    assert(env.parcel->id == env.expected_id);
                    assert(std::memcmp(env.parcel->body, env.expected_body.data(), 40U) == 0);
                    assert(env.parcel->tail_edge.get() == env.parcel.get());
                    assert(env.parcel->blob.size() == env.expected_blob_len
                           && env.parcel->blob[0] == (env.expected_id ^ 0x5555ULL));
                    assert(fin_reg.count_for(env.expected_fin_id) == 0);

                    if ((i & 1U) == 0U) {
                        auto g = cs.adopt(std::move(env.parcel));
                        adopted_roots.push_back(cs.pin(g));
                        adopted_indices.push_back(i);
                    } else {
                        env.parcel.reset();
                        assert(fin_reg.count_for(env.expected_fin_id) == 1);
                    }
                }
                cs.collect();
                for (std::size_t k = 0; k < adopted_roots.size(); ++k) {
                    const auto&            env = inbox[adopted_indices[k]];
                    const OracleGraphNode* g   = adopted_roots[k].get();
                    assert(g->id == env.expected_id);
                    assert(std::memcmp(g->body, env.expected_body.data(), 40U) == 0);
                    assert(g->tail_edge.get() == g);
                    assert(g->blob.size() == env.expected_blob_len && g->blob[0] == (env.expected_id ^ 0x5555ULL));
                    assert(fin_reg.count_for(env.expected_fin_id) == 0);
                }
            });
            for (auto& rt : adopted_roots) rt.reset();
            consumer_heap.collect();
        }
        assert(fin_reg.total_destroyed() == total_fins.load(std::memory_order_acquire));
    }
}

} // namespace

int main() {
    constexpr std::uint64_t BASE_SEED = 0xD0C78000CAFEBABEULL;

    std::printf("[1/6] Mirror-model oracle: Layer-2 full mode (make<T>, Union, new T, >32 roots, 5 MiB kLargeSpan, lexical_scope)...\n");
    run_layer2_graph_oracle(dct8::collection_mode::full, BASE_SEED + 1U);

    std::printf("[2/6] Mirror-model oracle: Layer-2 generational card-table full graph (scope::write, finalizers, Union, kLargeSpan)...\n");
    run_layer2_graph_oracle(dct8::collection_mode::generational, BASE_SEED + 2U);

    std::printf("[3/6] Mirror-model oracle: Layer-2 generational >8 mature blocks Minor GC + 512B straddling...\n");
    run_generational_minor_gc_oracle(BASE_SEED + 6U);

    std::printf("[4/6] Mirror-model oracle: Layer-1 CARD_TABLE + 2-bit SWAR TAGGED_SLOTS (tags 0..3) + 512B straddle...\n");
    run_card_table_swar_oracle(BASE_SEED + 3U);

    std::printf("[5/6] Mirror-model oracle: MANUAL 16B..128B + Tier-2/3/5MiB + cross-thread + orphan reclaim...\n");
    run_manual_mirror_oracle(BASE_SEED + 4U);

    std::printf("[6/6] Mirror-model oracle: 8-thread per-thread heaps + fast_reset + cross-thread parcel<T>/adopt...\n");
    run_8thread_concurrency_oracle(BASE_SEED + 5U);

    std::printf("ALL 6 Mirror-Model Differential Oracle suites PASSED!\n");
    return 0;
}
