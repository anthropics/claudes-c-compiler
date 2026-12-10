/* ---- COOL conservative garbage collector (emitted only with --cool-gc) ----
 * A conservative mark-and-sweep collector over COOL_MANAGED_ALLOC blocks.
 * Emitted after runtime_fns.c in the generated file, so it can use the
 * static output helpers (cool_write_str / cool_write_long) defined there.
 * Like the rest of the runtime it includes no libc headers; the few libc
 * functions it needs beyond the prelude's are declared here.
 *
 * Design:
 * - Every managed block is preceded by a CoolGCBlock header (block list
 *   link, user size, mark bit). The pointer the program sees is the
 *   address just past the header, so the COOL object layout (CoolHeader
 *   first) is unchanged.
 * - Roots: the stack, scanned word-by-word from the current frame up to
 *   the stack base captured by cool_gc_init() in the generated main()
 *   (x86-64 Linux: the stack grows down, so the base is the higher
 *   address). A setjmp() call flushes callee-saved registers into a
 *   stack buffer first, so register-held roots are scanned too. The
 *   generated code keeps no COOL object pointers in globals (all state
 *   hangs off the Main object, which lives in main's frame), so the
 *   stack scan covers the root set.
 * - Marking is conservative: any word that points into a managed block
 *   (at its start or into its interior) marks that block, whose contents
 *   are then scanned the same way. A raw integer that happens to look
 *   like a block address therefore retains the block -- the standard
 *   conservative trade-off. Boxed Int/Bool values are heap pointers, so
 *   genuine references are found reliably.
 * - Sweep returns unmarked blocks to free() and unlinks them.
 * - Allocation triggers a collection once the bytes allocated since the
 *   last collection pass a threshold (initially 64 KiB, then twice the
 *   live heap size, so the heap tracks the live set).
 */

extern char *getenv(const char *name);
extern int setjmp(void *env);

typedef struct CoolGCBlock {
    struct CoolGCBlock *next;
    unsigned long size;   /* user bytes, excluding this header */
    int marked;
} CoolGCBlock;

static CoolGCBlock *cool_gc_blocks = 0;
static unsigned long cool_gc_stack_base = 0;
static unsigned long cool_gc_since_last = 0;
static unsigned long cool_gc_threshold = 65536;
static unsigned long cool_gc_collections = 0;
static unsigned long cool_gc_total_allocated = 0;
static unsigned long cool_gc_live_bytes = 0;
static unsigned long cool_gc_live_blocks = 0;

void cool_gc_init(void *stack_base) {
    cool_gc_stack_base = (unsigned long)stack_base;
}

/* Mark worklist (plain malloc: never managed, freed after each cycle). */
static unsigned long *cool_gc_work = 0;
static unsigned long cool_gc_work_len = 0;
static unsigned long cool_gc_work_cap = 0;

static void cool_gc_work_push(unsigned long addr) {
    if (cool_gc_work_len == cool_gc_work_cap) {
        unsigned long ncap = cool_gc_work_cap ? cool_gc_work_cap * 2 : 1024;
        unsigned long *nw = (unsigned long *)malloc(ncap * sizeof(unsigned long));
        if (!nw) cool_fatal("out of memory", 0);
        unsigned long i;
        for (i = 0; i < cool_gc_work_len; i++) nw[i] = cool_gc_work[i];
        free(cool_gc_work);
        cool_gc_work = nw;
        cool_gc_work_cap = ncap;
    }
    cool_gc_work[cool_gc_work_len++] = addr;
}

/* If `w` points at or into a live managed block, mark it and queue its
 * contents for scanning. */
static void cool_gc_mark_word(unsigned long w) {
    CoolGCBlock *b;
    for (b = cool_gc_blocks; b; b = b->next) {
        unsigned long start = (unsigned long)(b + 1);
        if (w >= start && w < start + b->size) {
            if (!b->marked) {
                b->marked = 1;
                cool_gc_work_push(start);
            }
            return;
        }
    }
}

static void cool_gc_scan_range(unsigned long lo, unsigned long hi) {
    unsigned long a = lo & ~(unsigned long)7;
    if (a < lo) a += 8;
    for (; a + 8 <= hi; a += 8) {
        cool_gc_mark_word(*(unsigned long *)a);
    }
}

void cool_gc_collect(void) {
    /* Flush register state to the stack so register-held roots are in
     * the scanned range. The buffer is a local, hence inside it. */
    char jb[1024];
    unsigned long sp_anchor = 0;
    unsigned long lo;
    CoolGCBlock *b;
    CoolGCBlock **pp;

    (void)setjmp((void *)jb);

    /* Mark: drain the worklist, scanning each marked block's contents. */
    lo = (unsigned long)&sp_anchor;
    if ((unsigned long)jb < lo) lo = (unsigned long)jb;
    if (cool_gc_stack_base > lo) {
        cool_gc_scan_range(lo, cool_gc_stack_base + 8);
    }
    while (cool_gc_work_len > 0) {
        unsigned long start = cool_gc_work[--cool_gc_work_len];
        CoolGCBlock *blk = ((CoolGCBlock *)start) - 1;
        cool_gc_scan_range(start, start + blk->size);
    }

    /* Sweep: free unmarked blocks, clear marks on the survivors. */
    cool_gc_live_bytes = 0;
    cool_gc_live_blocks = 0;
    pp = &cool_gc_blocks;
    while (*pp) {
        b = *pp;
        if (!b->marked) {
            *pp = b->next;
            free((void *)b);
        } else {
            b->marked = 0;
            cool_gc_live_bytes += b->size;
            cool_gc_live_blocks++;
            pp = &b->next;
        }
    }

    cool_gc_since_last = 0;
    cool_gc_collections++;
    cool_gc_threshold = cool_gc_live_bytes * 2;
    if (cool_gc_threshold < 65536) cool_gc_threshold = 65536;
}

void *cool_gc_alloc(unsigned long size) {
    CoolGCBlock *b;
    if (size == 0) size = 8;
    cool_gc_since_last += size;
    cool_gc_total_allocated += size;
    if (cool_gc_since_last >= cool_gc_threshold && cool_gc_stack_base) {
        cool_gc_collect();
    }
    b = (CoolGCBlock *)malloc(sizeof(CoolGCBlock) + size);
    if (!b) cool_fatal("out of memory", 0);
    b->size = size;
    b->marked = 0;
    b->next = cool_gc_blocks;
    cool_gc_blocks = b;
    return (void *)(b + 1);
}

void cool_gc_print_stats(void) {
    const char *s = getenv("COOL_GC_STATS");
    if (!s || s[0] == '0' || s[0] == 0) return;
    /* One last collection so the live figures reflect the end state;
     * main's frame (and the Main object) is still on the stack here. */
    cool_gc_collect();
    cool_write_str(2, "COOL GC: ");
    cool_write_long(2, (long)cool_gc_collections);
    cool_write_str(2, " collections, ");
    cool_write_long(2, (long)cool_gc_live_bytes);
    cool_write_str(2, " bytes live in ");
    cool_write_long(2, (long)cool_gc_live_blocks);
    cool_write_str(2, " blocks, ");
    cool_write_long(2, (long)cool_gc_total_allocated);
    cool_write_str(2, " bytes total allocated\n");
}
