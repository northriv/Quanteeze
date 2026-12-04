// SPDX-License-Identifier: GPL-2.0-only OR LicenseRef-PolyForm-Shield-1.0.0
// Lock-free, zero-GIL C++ pread worker pool for Quanteeze Demand SSD streaming.
// Uses KAME atomic<T>, atomic_bounded_ring, and XWaitCell without mutexes, condvars, or raw new/delete.
//
// A read of two segments of HELP_MIN or more is read by its taker and idle workers together (qz_rd_help, on by
// default): its segments are claimed one at a time, the longest first (Ticket::claim, a fetch_add); the taker offers
// the ticket on help_ring to as many idle workers as it has such segments less one (each offer holds a reference of
// the ticket's); every reader counts off each segment it finishes (Ticket::left) and the one that counts off the last
// settles the ticket.  The first segment to fail keeps its errno and file; the rest are only counted off.  Nothing is
// allocated per read: help_ring is part of the pool, made once with it.
//
// On Linux a read past the file cache (`cache` 0) of a file allowed it (qz_rd_file_direct) goes by O_DIRECT: the
// segment's aligned blocks read into the worker's bounce buffer (BOUNCE bytes, made once, the first time that worker
// reads so), its bytes copied out.  A file whose filesystem refuses O_DIRECT (EINVAL at open or read) is read as
// before from then on: through the cache with its pages dropped after (POSIX_FADV_DONTNEED).  The Mac's F_NOCACHE
// reads are unchanged.
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include <climits>

#include <fcntl.h>
#include <unistd.h>

#include "atomic.h"
#include "atomic_queue.h"
#include "atomic_smart_ptr.h"
#include "xwaitcell.h"

#define API extern "C" __attribute__((visibility("default")))

namespace {

enum State : int { QUEUED = 0, TAKEN = 1, DONE = 2, FAILED = 3, CANCELLED = 4 };
constexpr int MAX_SEGMENTS = 12;
constexpr uint32_t SLAB = 4096;
constexpr uint32_t SLABS = 4;
constexpr unsigned TICKET_CAP = SLAB * SLABS;
constexpr unsigned RING_CAP = TICKET_CAP * 2;
constexpr int MAX_FILES = 4096;
constexpr int64_t CHUNK = int64_t(1) << 30;
constexpr unsigned NAP_US = 200000;
constexpr int64_t HELP_MIN = int64_t(256) << 10;   // a segment this long or longer is worth a helper's taking
constexpr unsigned HELP_RING = 1024;                // reads offered for help and not yet taken (each a reference)
constexpr int64_t BOUNCE = int64_t(4) << 20;        // a worker's O_DIRECT bounce buffer
constexpr int64_t ALIGN = 4096;                     // O_DIRECT's offsets, lengths and buffer aligned to this
constexpr int CACHED = INT_MIN;                     // read_direct's: not read by O_DIRECT, read it the cached way

inline int64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct Segment {
    int32_t file = -1;
    int64_t offset = 0;
    int64_t length = 0;
    uint8_t* dst = nullptr;
};

struct Ticket {
    atomic<uint64_t> tag{0};         // (gen << 1) | taken
    atomic<int> refs{0};
    atomic<int> caller_held{0};
    atomic<int> state{QUEUED};
    atomic<int> waiters{0};
    int cache = 1;
    int nseg = 0;
    int error = 0;
    int32_t failed_file = -1;
    int64_t taken_ns = 0;
    int64_t done_ns = 0;
    Segment seg[MAX_SEGMENTS];
    int order[MAX_SEGMENTS];         // the segments in the order they are claimed: the longest first
    int big = 0;                     // segments of HELP_MIN bytes or more
    atomic<int> claim{0};            // the next of `order` to read (its taker's and its helpers' fetch_add)
    atomic<int> left{0};             // segments not finished: the reader that counts it to 0 settles the ticket
    atomic<int> failing{0};          // a segment failed: its reader (the first, by compare-and-set) wrote error
    XWaitCell cell;

    uint32_t gen() const noexcept {
        return static_cast<uint32_t>(tag.load(std::memory_order_acquire) >> 1);
    }

    bool take(uint32_t g) noexcept {
        return tag.compare_set_strong(uint64_t(g) << 1, (uint64_t(g) << 1) | 1);
    }

    void settle(int s) noexcept {
        state.store(s, std::memory_order_release);
        std::atomic_thread_fence(std::memory_order_seq_cst);
        const int n = waiters.load(std::memory_order_acquire);
        for (int k = 0; k <= n; ++k) {
            cell.wake_one();
        }
    }

    int wait(int64_t usec, uint32_t g) noexcept {
        if (gen() != g) {
            return CANCELLED;
        }
        int st = state.load(std::memory_order_acquire);
        if (gen() != g) {
            return CANCELLED;
        }
        if (st >= DONE) {
            return st;
        }
        const int64_t until = usec > 0 ? now_ns() + usec * 1000 : 0;
        waiters.fetch_add(1, std::memory_order_acq_rel);
        for (;;) {
            const uint32_t cg = cell.gen();
            std::atomic_thread_fence(std::memory_order_seq_cst);
            st = state.load(std::memory_order_acquire);
            if (gen() != g) {
                st = CANCELLED;
                break;
            }
            if (st >= DONE) {
                break;
            }
            if (usec == 0) {
                st = -1;
                break;
            }
            unsigned nap = NAP_US;
            if (until > 0) {
                const int64_t left = (until - now_ns()) / 1000;
                if (left <= 0) {
                    st = -1;
                    break;
                }
                nap = static_cast<unsigned>(std::min<int64_t>(left, NAP_US));
            }
            cell.wait(cg, nap);
        }
        waiters.fetch_sub(1, std::memory_order_acq_rel);
        return st;
    }
};

struct WorkItem {
    uint32_t gen = 0;
    uint32_t index = 0;
};

struct FileSlot {
    atomic<int> ready{0};
    std::string path;
    atomic<int> fd_cached{-1};
    atomic<int> fd_nocache{-1};
    atomic<int> direct_ok{0};        // O_DIRECT allowed for it (qz_rd_file_direct)
    atomic<int> fd_direct{-1};       // its O_DIRECT descriptor, -1 not yet opened, -2 refused by its filesystem
    atomic<int> fd_refused{-1};      // an O_DIRECT descriptor its filesystem refused a read of (closed at shutdown:
                                     // another worker may be reading with it until then)
};

// A worker's O_DIRECT bounce buffer: BOUNCE bytes aligned to ALIGN, made the first time the worker reads by O_DIRECT.
struct Bounce {
    std::vector<uint8_t> bytes;

    uint8_t* get() {
        if (bytes.empty()) {
            bytes.resize(static_cast<size_t>(BOUNCE + ALIGN));
        }
        const uintptr_t at = reinterpret_cast<uintptr_t>(bytes.data());
        return bytes.data() + ((ALIGN - static_cast<int64_t>(at % ALIGN)) % ALIGN);
    }
};

struct Readers {
    atomic<int64_t> live_refs{1};
    atomic<int> closed_once{0};
    atomic<int> stop{0};
    long page_size = 4096;
    atomic<int> slab_state[SLABS];   // 0=empty, 1=allocating, 2=ready
    std::unique_ptr<Ticket[]> slab_mem[SLABS];
    atomic<Ticket*> slabs[SLABS];
    atomic_bounded_ring<uint32_t, RING_CAP> free_ring;
    atomic_bounded_ring<WorkItem, RING_CAP> ring_waited;
    atomic_bounded_ring<WorkItem, RING_CAP> ring_ahead;
    XWaitCell work_cell;
    atomic<int> n_files{0};
    std::unique_ptr<FileSlot[]> files;
    atomic<int64_t> submitted{0};
    atomic<int64_t> completed{0};
    atomic<int64_t> cancelled{0};
    atomic<int64_t> failed{0};
    atomic<int64_t> bytes_read{0};
    atomic<int64_t> refused{0};
    atomic<int64_t> queued_count{0};
    atomic_bounded_ring<WorkItem, HELP_RING> help_ring;   // reads offered for help (offer_help), each a reference
    atomic<int> help_on{1};                                // qz_rd_help
    atomic<int> idle{0};                                   // workers asleep in worker_loop: the helpers there are now
    atomic<int> workers{0};                                // the pool's threads (set before any starts)
    atomic<int64_t> helped{0};                             // segments read by helpers
    atomic<int64_t> direct{0};                             // segments read by O_DIRECT
    atomic<int64_t> direct_off{0};                         // files whose filesystem refused O_DIRECT
    std::vector<std::thread> threads;

    Readers() {
        const long ps = ::sysconf(_SC_PAGESIZE);
        page_size = ps > 0 ? ps : 4096;
        for (uint32_t s = 0; s < SLABS; ++s) {
            slab_state[s].store(0, std::memory_order_relaxed);
            slabs[s].store(nullptr, std::memory_order_relaxed);
        }
        files = std::make_unique<FileSlot[]>(MAX_FILES);
        init_slab(0);
    }

    void retain() noexcept {
        live_refs.fetch_add(1, std::memory_order_relaxed);
    }

    static void release_self(Readers* r) noexcept {
        if (r && r->live_refs.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            std::unique_ptr<Readers> bye(r);
        }
    }

    bool init_slab(uint32_t s) {
        if (s >= SLABS) {
            return false;
        }
        if (slab_state[s].compare_set_strong(0, 1)) {
            slab_mem[s] = std::make_unique<Ticket[]>(SLAB);
            slabs[s].store(slab_mem[s].get(), std::memory_order_release);
            for (uint32_t i = 0; i < SLAB; ++i) {
                while (!free_ring.push(s * SLAB + i)) {
                    pause4spin();
                }
            }
            slab_state[s].store(2, std::memory_order_release);
            return true;
        }
        while (slab_state[s].load(std::memory_order_acquire) == 1) {
            std::this_thread::yield();
        }
        return slab_state[s].load(std::memory_order_acquire) == 2;
    }

    Ticket* ticket_at(uint32_t idx) const noexcept {
        Ticket* base = slabs[idx / SLAB].load(std::memory_order_acquire);
        return base ? base + (idx % SLAB) : nullptr;
    }

    bool alloc_ticket(uint32_t& idx) {
        if (free_ring.pop(idx)) {
            return true;
        }
        for (uint32_t s = 1; s < SLABS; ++s) {
            if (slab_state[s].load(std::memory_order_acquire) != 2) {
                if (init_slab(s) && free_ring.pop(idx)) {
                    return true;
                }
            }
        }
        for (int spin = 0; spin < 64; ++spin) {
            if (free_ring.pop(idx)) {
                return true;
            }
            pause4spin();
        }
        return false;
    }

    void drop_ref(uint32_t idx) noexcept {
        Ticket* t = ticket_at(idx);
        if (!t) {
            return;
        }
        if (t->refs.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            const uint32_t next_gen = (static_cast<uint32_t>(t->tag.load(std::memory_order_relaxed) >> 1) + 1u) & 0x7fffffffu;
            t->tag.store(uint64_t(next_gen) << 1, std::memory_order_release);
            while (!free_ring.push(idx)) {
                pause4spin();
            }
            release_self(this);
        }
    }

    int open_fd(int32_t file_id, int cache) noexcept {
        if (file_id < 0 || file_id >= n_files.load(std::memory_order_acquire)) {
            return -EINVAL;
        }
        FileSlot& slot = files[file_id];
        while (!slot.ready.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        atomic<int>& fd_ref = cache ? slot.fd_cached : slot.fd_nocache;
        const int existing = fd_ref.load(std::memory_order_acquire);
        if (existing >= 0) {
            return existing;
        }
        const int nfd = ::open(slot.path.c_str(), O_RDONLY);
        if (nfd < 0) {
            return -errno;
        }
        if (!cache) {
#if defined(F_NOCACHE)
            ::fcntl(nfd, F_NOCACHE, 1);
#endif
        }
        int expected = -1;
        if (!fd_ref.compare_exchange_strong(expected, nfd, std::memory_order_acq_rel, std::memory_order_acquire)) {
            ::close(nfd);
            return expected;
        }
        return nfd;
    }

    // A read taken from the queue (the worker's reference): offered to idle workers where it has big segments
    // enough (offer_help), then its segments claimed and read until none is left (read_segments), as each helper
    // does; the worker's reference let go after.
    void run_item(const WorkItem& item, Bounce& bounce) noexcept {
        Ticket* t = ticket_at(item.index);
        if (!t || !t->take(item.gen)) {
            return;
        }
        queued_count.fetch_sub(1, std::memory_order_relaxed);
        t->taken_ns = now_ns();
        t->state.store(TAKEN, std::memory_order_release);
        if (t->big >= 2 && help_on.load(std::memory_order_acquire)) {
            offer_help(item, t);
        }
        read_segments(t, false, bounce);
        drop_ref(item.index);
    }

    // `t` offered on help_ring to as many idle workers as it has big segments less one (none where all are busy),
    // each offer a reference of the ticket's, taken before the push: the taker holds one meanwhile, so an offer the
    // ring refuses gives its reference back without the ticket going.
    void offer_help(const WorkItem& item, Ticket* t) noexcept {
        const int want = std::min({t->big - 1, workers.load(std::memory_order_acquire) - 1,
                                   idle.load(std::memory_order_acquire)});
        for (int k = 0; k < want; ++k) {
            t->refs.fetch_add(1, std::memory_order_acq_rel);
            if (!help_ring.push(item)) {
                t->refs.fetch_sub(1, std::memory_order_acq_rel);
                break;
            }
            work_cell.wake_one();
        }
    }

    // File `file`'s O_DIRECT descriptor, or -1: not allowed it, or its filesystem refuses O_DIRECT.
    int direct_fd(int32_t file) noexcept {
#if defined(__linux__) && defined(O_DIRECT)
        if (file < 0 || file >= n_files.load(std::memory_order_acquire)) {
            return -1;
        }
        FileSlot& slot = files[file];
        if (!slot.direct_ok.load(std::memory_order_acquire)) {
            return -1;
        }
        const int existing = slot.fd_direct.load(std::memory_order_acquire);
        if (existing != -1) {
            return existing >= 0 ? existing : -1;
        }
        const int nfd = ::open(slot.path.c_str(), O_RDONLY | O_DIRECT);
        if (nfd < 0) {
            if (errno == EINVAL) {
                refuse_direct(slot);
            }
            return -1;
        }
        int expected = -1;
        if (!slot.fd_direct.compare_exchange_strong(expected, nfd, std::memory_order_acq_rel, std::memory_order_acquire)) {
            ::close(nfd);
            return expected >= 0 ? expected : -1;
        }
        return nfd;
#else
        (void)file;
        return -1;
#endif
    }

    void refuse_direct(FileSlot& slot) noexcept {
        int was = slot.fd_direct.load(std::memory_order_acquire);
        while (was != -2) {
            if (slot.fd_direct.compare_exchange_weak(was, -2, std::memory_order_acq_rel, std::memory_order_acquire)) {
                direct_off.fetch_add(1, std::memory_order_relaxed);
                if (was >= 0) {
                    slot.fd_refused.store(was, std::memory_order_release);
                }
                return;
            }
        }
    }

    // A segment read by O_DIRECT: its aligned blocks, BOUNCE bytes at a time, into the worker's bounce buffer and its
    // own bytes copied out.  0, the errno (-1: past the file's end), or CACHED: not by O_DIRECT (none allowed, or its
    // filesystem refused it: the whole segment to be read the cached way).
    int read_direct(const Segment& sg, int64_t& read, Bounce& bounce) noexcept {
        const int fd = direct_fd(sg.file);
        if (fd < 0) {
            return CACHED;
        }
        uint8_t* buf = bounce.get();
        const int64_t end = sg.offset + sg.length;
        int64_t pos = sg.offset;
        while (pos < end) {
            const int64_t start = pos - pos % ALIGN;
            const int64_t span = end - start;
            const int64_t want = std::min<int64_t>(BOUNCE, (span + ALIGN - 1) / ALIGN * ALIGN);
            const ssize_t got = ::pread(fd, buf, static_cast<size_t>(want), static_cast<off_t>(start));
            if (got < 0) {
                if (errno == EINTR) {
                    continue;
                }
                if (errno == EINVAL) {
                    refuse_direct(files[sg.file]);
                    return CACHED;
                }
                return errno;
            }
            const int64_t until = std::min<int64_t>(end, start + got);
            if (until <= pos) {
                return -1;                                // past the file's end
            }
            std::memcpy(sg.dst + (pos - sg.offset), buf + (pos - start), static_cast<size_t>(until - pos));
            pos = until;
        }
        read = sg.length;
        direct.fetch_add(1, std::memory_order_relaxed);
        return 0;
    }

    // One segment read into its destination: 0, or the errno (-1: past the file's end) with its file.
    int read_segment(const Segment& sg, int cache, int64_t& read, Bounce& bounce) noexcept {
        if (!cache && sg.length > 0) {
            const int got = read_direct(sg, read, bounce);
            if (got != CACHED) {
                return got;
            }
        }
        const int fd = open_fd(sg.file, cache);
        if (fd < 0) {
            return -fd;
        }
        int64_t done = 0;
        while (done < sg.length) {
            const size_t want = static_cast<size_t>(std::min<int64_t>(sg.length - done, CHUNK));
            const ssize_t got = ::pread(fd, sg.dst + done, want, static_cast<off_t>(sg.offset + done));
            if (got < 0) {
                if (errno == EINTR) {
                    continue;
                }
                return errno;
            }
            if (got == 0) {
                return -1;
            }
            done += got;
        }
        read = done;
        if (!cache) {
#if defined(__linux__) && defined(POSIX_FADV_DONTNEED)
            const int64_t ps = page_size;
            const int64_t first = (sg.offset / ps) * ps;
            const int64_t end = ((sg.offset + sg.length + ps - 1) / ps) * ps;
            if (end > first) {
                ::posix_fadvise(fd, static_cast<off_t>(first), static_cast<off_t>(end - first), POSIX_FADV_DONTNEED);
            }
#endif
        }
        return 0;
    }

    // The segments of `t` claimed one at a time, the longest first, and read -- by its taker or by a helper -- until
    // none is left; after a segment failed, the rest only counted off.  The reader that counts off the last settles
    // the ticket, every segment's bytes and the first failure's errno written before (left's acq_rel decrement, then
    // settle's release).
    void read_segments(Ticket* t, bool helper, Bounce& bounce) noexcept {
        for (;;) {
            const int q = t->claim.fetch_add(1, std::memory_order_acq_rel);
            if (q >= t->nseg) {
                return;
            }
            const Segment& sg = t->seg[t->order[q]];
            if (!t->failing.load(std::memory_order_acquire)) {
                int64_t read = 0;
                const int err = read_segment(sg, t->cache, read, bounce);
                if (read > 0) {
                    bytes_read.fetch_add(read, std::memory_order_relaxed);
                }
                if (err != 0 && t->failing.compare_set_strong(0, 1)) {
                    t->error = err;
                    t->failed_file = sg.file;
                }
                if (helper) {
                    helped.fetch_add(1, std::memory_order_relaxed);
                }
            }
            if (t->left.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                t->done_ns = now_ns();
                if (t->failing.load(std::memory_order_acquire)) {
                    failed.fetch_add(1, std::memory_order_relaxed);
                    t->settle(FAILED);
                } else {
                    completed.fetch_add(1, std::memory_order_relaxed);
                    t->settle(DONE);
                }
            }
        }
    }

    // A read under way offered for help first (its offer's reference: the segments left shared, then let go), else
    // the queue's next.
    bool work_once(Bounce& bounce) noexcept {
        WorkItem item;
        if (help_ring.pop(item)) {
            read_segments(ticket_at(item.index), true, bounce);
            drop_ref(item.index);
            return true;
        }
        if (ring_waited.pop(item) || ring_ahead.pop(item)) {
            run_item(item, bounce);
            return true;
        }
        return false;
    }

    void worker_loop() noexcept {
        Bounce bounce;                                     // (its bytes made on its first O_DIRECT read)
        for (;;) {
            if (work_once(bounce)) {
                continue;
            }
            const uint32_t cg = work_cell.gen();
            idle.fetch_add(1, std::memory_order_acq_rel);
            std::atomic_thread_fence(std::memory_order_seq_cst);
            if (work_once(bounce)) {
                idle.fetch_sub(1, std::memory_order_acq_rel);
                continue;
            }
            if (stop.load(std::memory_order_acquire)) {
                idle.fetch_sub(1, std::memory_order_acq_rel);
                break;
            }
            work_cell.wait(cg, NAP_US);
            idle.fetch_sub(1, std::memory_order_acq_rel);
        }
    }

    void drain_remaining(atomic_bounded_ring<WorkItem, RING_CAP>& ring) noexcept {
        WorkItem item;
        while (ring.pop(item)) {
            Ticket* t = ticket_at(item.index);
            if (t && t->take(item.gen)) {
                queued_count.fetch_sub(1, std::memory_order_relaxed);
                cancelled.fetch_add(1, std::memory_order_relaxed);
                t->settle(CANCELLED);
                drop_ref(item.index);
            }
        }
    }

    void shutdown() noexcept {
        stop.store(1, std::memory_order_release);
        std::atomic_thread_fence(std::memory_order_seq_cst);
        const size_t wakes = threads.size() * 2 + 8;
        for (size_t i = 0; i < wakes; ++i) {
            work_cell.wake_one();
        }
        for (auto& th : threads) {
            if (th.joinable()) {
                th.join();
            }
        }
        drain_remaining(ring_waited);
        drain_remaining(ring_ahead);
        WorkItem offered;
        while (help_ring.pop(offered)) {             // (offers no worker took: their references let go)
            drop_ref(offered.index);
        }
        const int nf = std::min(MAX_FILES, n_files.load(std::memory_order_acquire));
        for (int i = 0; i < nf; ++i) {
            const int fc = files[i].fd_cached.exchange(-1, std::memory_order_acq_rel);
            if (fc >= 0) {
                ::close(fc);
            }
            const int fn = files[i].fd_nocache.exchange(-1, std::memory_order_acq_rel);
            if (fn >= 0) {
                ::close(fn);
            }
            const int fdd = files[i].fd_direct.exchange(-1, std::memory_order_acq_rel);
            if (fdd >= 0) {
                ::close(fdd);
            }
            const int fdr = files[i].fd_refused.exchange(-1, std::memory_order_acq_rel);
            if (fdr >= 0) {
                ::close(fdr);
            }
        }
    }
};

inline bool valid_tok(Readers* r, int64_t tok, uint32_t& gen, uint32_t& idx, Ticket*& t) noexcept {
    if (!r || tok < 0) {
        return false;
    }
    gen = static_cast<uint32_t>(static_cast<uint64_t>(tok) >> 32);
    idx = static_cast<uint32_t>(static_cast<uint64_t>(tok));
    if (idx >= TICKET_CAP) {
        return false;
    }
    t = r->ticket_at(idx);
    return t != nullptr;
}

}  // namespace

API void* qz_rd_new(int workers) {
    auto owned = std::make_unique<Readers>();
    Readers* r = owned.get();
    const int n = workers >= 0 ? workers : 1;
    r->workers.store(n, std::memory_order_release);
    r->threads.reserve(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        r->threads.emplace_back([r] { r->worker_loop(); });
    }
    return owned.release();
}

API void qz_rd_free(void* h) {
    Readers* r = static_cast<Readers*>(h);
    if (!r) {
        return;
    }
    if (r->closed_once.compare_set_strong(0, 1)) {
        r->shutdown();
        Readers::release_self(r);
    }
}

API int32_t qz_rd_file(void* h, const char* path) {
    Readers* r = static_cast<Readers*>(h);
    if (!r || !path || r->stop.load(std::memory_order_acquire)) {
        return -1;
    }
    int idx = r->n_files.load(std::memory_order_acquire);
    for (;;) {
        if (idx >= MAX_FILES) {
            return -1;
        }
        if (r->n_files.compare_exchange_weak(idx, idx + 1, std::memory_order_acq_rel, std::memory_order_acquire)) {
            break;
        }
    }
    r->files[idx].path = path;
    r->files[idx].ready.store(1, std::memory_order_release);
    return static_cast<int32_t>(idx);
}

API int64_t qz_rd_submit(void* h, int priority, int cache, int nseg, const int32_t* files, const int64_t* offsets,
                         const int64_t* lengths, const uint64_t* dsts) {
    Readers* r = static_cast<Readers*>(h);
    if (!r || r->stop.load(std::memory_order_acquire) || nseg <= 0 || nseg > MAX_SEGMENTS
        || !files || !offsets || !lengths || !dsts) {
        return -2;
    }
    const int nf = r->n_files.load(std::memory_order_acquire);
    for (int s = 0; s < nseg; ++s) {
        if (files[s] < 0 || files[s] >= nf || offsets[s] < 0 || lengths[s] < 0 || (lengths[s] > 0 && dsts[s] == 0)) {
            return -2;
        }
    }
    uint32_t idx = 0;
    if (!r->alloc_ticket(idx)) {
        r->refused.fetch_add(1, std::memory_order_relaxed);
        return -1;
    }
    r->retain();
    Ticket* t = r->ticket_at(idx);
    const uint32_t g = t->gen();
    t->cache = cache ? 1 : 0;
    t->nseg = nseg;
    t->error = 0;
    t->failed_file = -1;
    t->taken_ns = 0;
    t->done_ns = 0;
    t->big = 0;
    for (int s = 0; s < nseg; ++s) {
        t->seg[s] = Segment{files[s], offsets[s], lengths[s], reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(dsts[s]))};
        t->order[s] = s;
        t->big += lengths[s] >= HELP_MIN;
    }
    std::stable_sort(t->order, t->order + nseg, [t](int a, int b) { return t->seg[a].length > t->seg[b].length; });
    t->claim.store(0, std::memory_order_relaxed);
    t->left.store(nseg, std::memory_order_relaxed);
    t->failing.store(0, std::memory_order_relaxed);
    t->state.store(QUEUED, std::memory_order_release);
    t->caller_held.store(1, std::memory_order_release);
    t->refs.store(2, std::memory_order_release);
    r->queued_count.fetch_add(1, std::memory_order_relaxed);
    const WorkItem item{g, idx};
    const bool pushed = (priority == 0) ? r->ring_waited.push(item) : r->ring_ahead.push(item);
    if (!pushed) {
        r->queued_count.fetch_sub(1, std::memory_order_relaxed);
        t->caller_held.store(0, std::memory_order_relaxed);
        t->refs.store(0, std::memory_order_release);
        while (!r->free_ring.push(idx)) {
            pause4spin();
        }
        r->refused.fetch_add(1, std::memory_order_relaxed);
        Readers::release_self(r);
        return -1;
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (r->stop.load(std::memory_order_acquire)) {
        r->drain_remaining(r->ring_waited);
        r->drain_remaining(r->ring_ahead);
    } else {
        r->submitted.fetch_add(1, std::memory_order_relaxed);
        r->work_cell.wake_one();
    }
    return static_cast<int64_t>((uint64_t(g) << 32) | idx);
}

API int32_t qz_rd_wait(void* h, int64_t tok, int64_t timeout_us, int32_t* err_out, int32_t* file_out) {
    Readers* r = static_cast<Readers*>(h);
    uint32_t gen = 0, idx = 0;
    Ticket* t = nullptr;
    if (!valid_tok(r, tok, gen, idx, t)) {
        return -1;
    }
    const int st = t->wait(timeout_us, gen);
    if (st == FAILED && t->gen() == gen) {
        if (err_out) *err_out = t->error;
        if (file_out) *file_out = t->failed_file;
    }
    return static_cast<int32_t>(st);
}

API int32_t qz_rd_status(void* h, int64_t tok) {
    Readers* r = static_cast<Readers*>(h);
    uint32_t gen = 0, idx = 0;
    Ticket* t = nullptr;
    if (!valid_tok(r, tok, gen, idx, t) || t->gen() != gen) {
        return CANCELLED;
    }
    const int st = t->state.load(std::memory_order_acquire);
    if (t->gen() != gen) {
        return CANCELLED;
    }
    return static_cast<int32_t>(st);
}

API int32_t qz_rd_cancel(void* h, int64_t tok) {
    Readers* r = static_cast<Readers*>(h);
    uint32_t gen = 0, idx = 0;
    Ticket* t = nullptr;
    if (!valid_tok(r, tok, gen, idx, t) || t->gen() != gen) {
        return 0;
    }
    if (t->take(gen)) {
        r->queued_count.fetch_sub(1, std::memory_order_relaxed);
        r->cancelled.fetch_add(1, std::memory_order_relaxed);
        t->settle(CANCELLED);
        r->drop_ref(idx);
        return 1;
    }
    return 0;
}

API void qz_rd_times(void* h, int64_t tok, int64_t* out) {
    if (!out) {
        return;
    }
    out[0] = 0;
    out[1] = 0;
    Readers* r = static_cast<Readers*>(h);
    uint32_t gen = 0, idx = 0;
    Ticket* t = nullptr;
    if (!valid_tok(r, tok, gen, idx, t) || t->gen() != gen) {
        return;
    }
    const int64_t taken = t->taken_ns;
    const int64_t done = t->done_ns;
    if (t->gen() == gen) {
        out[0] = taken;
        out[1] = done;
    }
}

API int64_t qz_rd_backlog(void* h) {
    Readers* r = static_cast<Readers*>(h);
    if (!r) {
        return 0;
    }
    const int64_t q = r->queued_count.load(std::memory_order_relaxed);
    return q > 0 ? q : 0;
}

API void qz_rd_release(void* h, int64_t tok) {
    Readers* r = static_cast<Readers*>(h);
    uint32_t gen = 0, idx = 0;
    Ticket* t = nullptr;
    if (!valid_tok(r, tok, gen, idx, t) || t->gen() != gen) {
        return;
    }
    if (t->caller_held.exchange(0, std::memory_order_acq_rel) == 1) {
        r->drop_ref(idx);
    }
}

API void qz_rd_counts(void* h, int64_t* out) {
    Readers* r = static_cast<Readers*>(h);
    if (!r || !out) {
        return;
    }
    out[0] = r->submitted.load(std::memory_order_relaxed);
    out[1] = r->completed.load(std::memory_order_relaxed);
    out[2] = r->cancelled.load(std::memory_order_relaxed);
    out[3] = r->failed.load(std::memory_order_relaxed);
    out[4] = r->bytes_read.load(std::memory_order_relaxed);
    out[5] = r->refused.load(std::memory_order_relaxed);
    out[6] = r->helped.load(std::memory_order_relaxed);
    out[7] = r->direct.load(std::memory_order_relaxed);
    out[8] = r->direct_off.load(std::memory_order_relaxed);
}

// File `fid` read past the file cache by O_DIRECT where its filesystem takes it (`on` 1), or the cached way with its
// pages dropped after (0, the default).  Whether this build can (Linux with O_DIRECT).
API int32_t qz_rd_file_direct(void* h, int32_t fid, int on) {
    Readers* r = static_cast<Readers*>(h);
#if defined(__linux__) && defined(O_DIRECT)
    if (!r || fid < 0 || fid >= r->n_files.load(std::memory_order_acquire)) {
        return 0;
    }
    r->files[fid].direct_ok.store(on ? 1 : 0, std::memory_order_release);
    return 1;
#else
    (void)r;
    (void)fid;
    (void)on;
    return 0;
#endif
}

// Whether a read of two segments of HELP_MIN or more is read by idle workers with its taker (1, the default), or by
// its taker alone (0).
API void qz_rd_help(void* h, int on) {
    Readers* r = static_cast<Readers*>(h);
    if (r) {
        r->help_on.store(on ? 1 : 0, std::memory_order_release);
    }
}
