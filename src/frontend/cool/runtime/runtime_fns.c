/* ---- COOL runtime functions (emitted by the ccc COOL frontend) ----
 * Implements the basic classes (Object, IO, Int, Bool, String) and the
 * shared runtime helpers. Relies on the generated class tables
 * (cool_class_names / cool_class_parents / cool_class_sizes /
 * cool_ctor_table), the TAG_* constants, the CVT_* vtable struct types,
 * and the method prototypes emitted before this section.
 *
 * Memory management: by default objects are malloc'd and never freed.
 * With --cool-gc (COOL_GC defined), every allocation of COOL data goes
 * through COOL_MANAGED_ALLOC and is reclaimed by the conservative
 * mark-and-sweep collector in gc.c. Transient C buffers (the input line
 * reader below) always use plain malloc/free.
 */

static void cool_write_str(int fd, const char *s) {
    long len = 0;
    while (s[len]) len++;
    while (len > 0) {
        long n = write(fd, s, (unsigned long)len);
        if (n <= 0) return;
        s += n;
        len -= n;
    }
}

static void cool_write_long(int fd, long v) {
    char buf[32];
    int i = 31;
    int neg = 0;
    buf[i] = 0;
    if (v == 0) {
        buf[--i] = '0';
    } else {
        if (v < 0) { neg = 1; v = -v; }
        while (v > 0) {
            buf[--i] = (char)('0' + (v % 10));
            v /= 10;
        }
        if (neg) buf[--i] = '-';
    }
    cool_write_str(fd, buf + i);
}

static void cool_fatal(const char *msg, long line) {
    cool_write_str(2, "Runtime error: ");
    cool_write_str(2, msg);
    if (line > 0) {
        cool_write_str(2, " (line ");
        cool_write_long(2, line);
        cool_write_str(2, ")");
    }
    cool_write_str(2, "\n");
    exit(1);
}

void cool_dispatch_void(long line) { cool_fatal("dispatch on void", line); }
void cool_case_void(long line) { cool_fatal("case on void", line); }
void cool_case_no_match(long line) {
    cool_fatal("case without a matching branch", line);
}

void *cool_alloc(unsigned long size, const void *vt, int tag) {
    CoolHeader *o = (CoolHeader *)COOL_MANAGED_ALLOC(size);
    if (!o) cool_fatal("out of memory", 0);
    o->vt = vt;
    o->tag = tag;
    return (void *)o;
}

void *cool_new_by_tag(int tag) {
    return cool_ctor_table[tag]();
}

int cool_is_subclass_tag(int a, int b) {
    int cur = a;
    while (cur >= 0) {
        if (cur == b) return 1;
        cur = cool_class_parents[cur];
    }
    return 0;
}

/* ---- Basic class vtables ----
 * Field order must match the method order the frontend assigns to each
 * basic class: Object's methods first (abort, type_name, copy), then the
 * class's own methods in declaration order. */

const struct CVT_Object cool_vt_Object = {
    m_Object_abort, m_Object_type_name, m_Object_copy
};
const struct CVT_IO cool_vt_IO = {
    m_Object_abort, m_Object_type_name, m_Object_copy,
    m_IO_out_string, m_IO_out_int, m_IO_in_string, m_IO_in_int, m_IO_out_bool
};
const struct CVT_Int cool_vt_Int = {
    m_Object_abort, m_Object_type_name, m_Object_copy
};
const struct CVT_Bool cool_vt_Bool = {
    m_Object_abort, m_Object_type_name, m_Object_copy
};
const struct CVT_String cool_vt_String = {
    m_Object_abort, m_Object_type_name, m_Object_copy,
    m_String_length, m_String_concat, m_String_substr
};

/* ---- Boxing helpers ---- */

void *cool_box_int(long v) {
    struct CObj_Int *o = (struct CObj_Int *)cool_alloc(
        sizeof(struct CObj_Int), &cool_vt_Int, TAG_Int);
    o->v = v;
    return (void *)o;
}

void *cool_box_bool(long v) {
    struct CObj_Bool *o = (struct CObj_Bool *)cool_alloc(
        sizeof(struct CObj_Bool), &cool_vt_Bool, TAG_Bool);
    o->v = v ? 1 : 0;
    return (void *)o;
}

void *cool_box_string(const char *data, long len) {
    struct CObj_String *o = (struct CObj_String *)cool_alloc(
        sizeof(struct CObj_String), &cool_vt_String, TAG_String);
    char *copy = (char *)COOL_MANAGED_ALLOC((unsigned long)(len + 1));
    if (!copy) cool_fatal("out of memory", 0);
    memcpy(copy, data, (unsigned long)len);
    copy[len] = 0;
    o->len = len;
    o->data = copy;
    return (void *)o;
}

long cool_unbox_int(void *o) { return ((struct CObj_Int *)o)->v; }
long cool_unbox_bool(void *o) { return ((struct CObj_Bool *)o)->v; }

void *cool_eq(void *a, void *b) {
    if (a == b) return cool_box_bool(1);
    if (!a || !b) return cool_box_bool(0);
    int tag = ((CoolHeader *)a)->tag;
    if (tag != ((CoolHeader *)b)->tag) return cool_box_bool(0);
    if (tag == TAG_Int) {
        return cool_box_bool(cool_unbox_int(a) == cool_unbox_int(b));
    }
    if (tag == TAG_Bool) {
        return cool_box_bool(cool_unbox_bool(a) == cool_unbox_bool(b));
    }
    if (tag == TAG_String) {
        struct CObj_String *sa = (struct CObj_String *)a;
        struct CObj_String *sb = (struct CObj_String *)b;
        if (sa->len != sb->len) return cool_box_bool(0);
        return cool_box_bool(
            memcmp(sa->data, sb->data, (unsigned long)sa->len) == 0);
    }
    return cool_box_bool(0);
}

void *cool_div(void *a, void *b, long line) {
    long d = cool_unbox_int(b);
    if (d == 0) cool_fatal("division by zero", line);
    return cool_box_int(cool_unbox_int(a) / d);
}

/* ---- Basic class constructors ---- */

void *cool_new_Object(void) {
    return cool_alloc(sizeof(struct CObj_Object), &cool_vt_Object, TAG_Object);
}
void *cool_new_IO(void) {
    return cool_alloc(sizeof(struct CObj_IO), &cool_vt_IO, TAG_IO);
}
void *cool_new_Int(void) { return cool_box_int(0); }
void *cool_new_Bool(void) { return cool_box_bool(0); }
void *cool_new_String(void) { return cool_box_string("", 0); }

/* ---- Object methods ---- */

void *m_Object_abort(void *self) {
    cool_write_str(2, "Abort called from class ");
    cool_write_str(2, cool_class_names[((CoolHeader *)self)->tag]);
    cool_write_str(2, "\n");
    exit(1);
    return 0;
}

void *m_Object_type_name(void *self) {
    const char *name = cool_class_names[((CoolHeader *)self)->tag];
    long len = 0;
    while (name[len]) len++;
    return cool_box_string(name, len);
}

void *m_Object_copy(void *self) {
    int tag = ((CoolHeader *)self)->tag;
    unsigned long size = cool_class_sizes[tag];
    void *copy = COOL_MANAGED_ALLOC(size);
    if (!copy) cool_fatal("out of memory", 0);
    memcpy(copy, self, size);
    return copy;
}

/* ---- IO methods ---- */

static void cool_read_line(char **out_buf, long *out_len) {
    long cap = 64;
    long len = 0;
    char *buf = (char *)malloc((unsigned long)cap);
    if (!buf) cool_fatal("out of memory", 0);
    while (1) {
        char c;
        long n = read(0, &c, 1);
        if (n <= 0) break;       /* EOF */
        if (c == '\n') break;
        if (len + 2 >= cap) {
            cap *= 2;
            char *nb = (char *)malloc((unsigned long)cap);
            if (!nb) cool_fatal("out of memory", 0);
            memcpy(nb, buf, (unsigned long)len);
            free(buf);
            buf = nb;
        }
        buf[len++] = c;
    }
    buf[len] = 0;
    *out_buf = buf;
    *out_len = len;
}

void *m_IO_out_string(void *self, void *x) {
    struct CObj_String *s = (struct CObj_String *)x;
    long off = 0;
    while (off < s->len) {
        long n = write(1, s->data + off, (unsigned long)(s->len - off));
        if (n <= 0) break;
        off += n;
    }
    return self;
}

void *m_IO_out_int(void *self, void *x) {
    cool_write_long(1, cool_unbox_int(x));
    return self;
}

void *m_IO_out_bool(void *self, void *x) {
    cool_write_str(1, cool_unbox_bool(x) ? "true" : "false");
    return self;
}

void *m_IO_in_string(void *self) {
    (void)self;
    char *buf;
    long len;
    cool_read_line(&buf, &len);
    void *result = cool_box_string(buf, len);
    free(buf);
    return result;
}

void *m_IO_in_int(void *self) {
    (void)self;
    char *buf;
    long len;
    cool_read_line(&buf, &len);
    long v = strtol(buf, (char **)0, 10);
    free(buf);
    return cool_box_int(v);
}

/* ---- String methods ---- */

void *m_String_length(void *self) {
    return cool_box_int(((struct CObj_String *)self)->len);
}

void *m_String_concat(void *self, void *other) {
    struct CObj_String *a = (struct CObj_String *)self;
    struct CObj_String *b = (struct CObj_String *)other;
    long len = a->len + b->len;
    char *data = (char *)COOL_MANAGED_ALLOC((unsigned long)(len + 1));
    if (!data) cool_fatal("out of memory", 0);
    memcpy(data, a->data, (unsigned long)a->len);
    memcpy(data + a->len, b->data, (unsigned long)b->len);
    data[len] = 0;
    struct CObj_String *o = (struct CObj_String *)cool_alloc(
        sizeof(struct CObj_String), &cool_vt_String, TAG_String);
    o->len = len;
    o->data = data;
    return (void *)o;
}

void *m_String_substr(void *self, void *iobj, void *lobj) {
    struct CObj_String *s = (struct CObj_String *)self;
    long i = cool_unbox_int(iobj);
    long l = cool_unbox_int(lobj);
    if (i < 0 || l < 0 || i + l > s->len) {
        cool_write_str(2, "Runtime error: substring out of range\n");
        exit(1);
    }
    return cool_box_string(s->data + i, l);
}
