/* ---- COOL runtime prelude (emitted by the ccc COOL frontend) ----
 * Self-contained: no libc headers are included; the handful of libc
 * functions used are declared directly so the generated file compiles
 * with any C99 compiler, including ccc itself.
 *
 * Object representation: every COOL object begins with a CoolHeader
 * (vtable pointer + runtime class tag). Int, Bool and String are boxed
 * heap objects. COOL "void" is represented by a NULL pointer.
 */
extern void *malloc(unsigned long size);
extern void free(void *ptr);
extern void exit(int status);
extern long write(int fd, const void *buf, unsigned long count);
extern long read(int fd, void *buf, unsigned long count);
extern long strtol(const char *s, char **end, int base);
extern void *memcpy(void *dst, const void *src, unsigned long n);
extern int memcmp(const void *a, const void *b, unsigned long n);

typedef struct CoolHeader {
    const void *vt;
    int tag;
} CoolHeader;

struct CObj_Object { CoolHeader h; };
struct CObj_IO { CoolHeader h; };
struct CObj_Int { CoolHeader h; long v; };
struct CObj_Bool { CoolHeader h; long v; };
struct CObj_String { CoolHeader h; long len; char *data; };

/* Garbage collector interface (runtime/gc.c), present only when the
 * frontend was run with --cool-gc, which emits `#define COOL_GC 1`
 * before this prelude. COOL_MANAGED_ALLOC is the single switch the
 * runtime uses for every allocation that holds COOL data (objects and
 * string buffers): the collector in GC mode, plain malloc otherwise. */
#ifdef COOL_GC
void *cool_gc_alloc(unsigned long size);
void cool_gc_collect(void);
void cool_gc_init(void *stack_base);
void cool_gc_print_stats(void);
#define COOL_MANAGED_ALLOC(size) cool_gc_alloc(size)
#else
#define COOL_MANAGED_ALLOC(size) malloc(size)
#endif

/* Runtime helpers (defined in the runtime section of the generated file). */
void *cool_alloc(unsigned long size, const void *vt, int tag);
void *cool_new_by_tag(int tag);
void *cool_box_int(long v);
void *cool_box_bool(long v);
void *cool_box_string(const char *data, long len);
long cool_unbox_int(void *o);
long cool_unbox_bool(void *o);
void *cool_eq(void *a, void *b);
void *cool_div(void *a, void *b, long line);
int cool_is_subclass_tag(int a, int b);
void cool_dispatch_void(long line);
void cool_case_void(long line);
void cool_case_no_match(long line);
