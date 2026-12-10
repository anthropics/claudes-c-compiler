//! Code generation: COOL AST -> C99 source.
//!
//! Object representation (see also COOL.md):
//! - Every value is a `void *` pointing at a heap object whose first member
//!   is a `CoolHeader` (vtable pointer + runtime class tag). COOL void is a
//!   NULL pointer. Int/Bool/String are boxed objects.
//! - Each class `C` gets `struct CObj_C` whose fields are all attributes
//!   (inherited first, in declaration order), so a subclass object can be
//!   cast to any ancestor's struct type.
//! - Each class `C` gets a vtable type `struct CVT_C` whose fields are all
//!   methods visible in `C` (inherited first); a subclass vtable extends its
//!   parent's as a prefix, so dynamic dispatch casts the receiver's vtable
//!   to the *static* type's vtable struct and calls through it.
//! - Static dispatch calls the target class's implementation function
//!   directly. `new SELF_TYPE` dispatches through the runtime class tag.
//! - `case` picks, among the branches whose type is an ancestor-or-self of
//!   the scrutinee's runtime tag, the one with the greatest inheritance
//!   depth (in a single-inheritance hierarchy that is the closest match).
//!
//! The generated file is: runtime prelude, generated class declarations
//! and tables, runtime functions, then per-class vtables, constructors,
//! method bodies, and a C `main` that constructs `Main` and calls `main()`.

use std::collections::HashMap;

use super::ast::*;
use super::checker::{ClassInfo, ProgramInfo};

const PRELUDE: &str = include_str!("runtime/prelude.c");
const RUNTIME_FNS: &str = include_str!("runtime/runtime_fns.c");
const GC_FNS: &str = include_str!("runtime/gc.c");

pub fn generate(_program: &Program, info: &ProgramInfo, gc: bool) -> String {
    let mut g = TopGen { info, out: String::new(), gc };
    g.run();
    g.out
}

struct TopGen<'a> {
    info: &'a ProgramInfo,
    out: String,
    gc: bool,
}

impl<'a> TopGen<'a> {
    fn tag(&self, name: &str) -> usize {
        self.info.classes.iter().position(|c| c.name == name).unwrap()
    }

    fn run(&mut self) {
        let info = self.info;
        if self.gc {
            // Switch the runtime (prelude + runtime_fns + gc.c) into
            // garbage-collected mode before anything else is emitted.
            self.out.push_str("#define COOL_GC 1\n");
        }
        self.out.push_str(PRELUDE);
        self.out.push('\n');

        // ---- Tag constants ----
        for (i, c) in info.classes.iter().enumerate() {
            self.out.push_str(&format!("#define TAG_{} {}\n", c.name, i));
        }
        self.out.push('\n');

        // ---- Object structs for user classes ----
        for c in info.classes.iter().filter(|c| !c.builtin) {
            self.out.push_str(&format!("struct CObj_{} {{\n    CoolHeader h;\n", c.name));
            for a in &c.attrs {
                self.out.push_str(&format!("    void *a_{};\n", a.name));
            }
            self.out.push_str("};\n");
        }
        self.out.push('\n');

        // ---- Vtable structs for all classes ----
        for c in &info.classes {
            self.out.push_str(&format!("struct CVT_{} {{\n", c.name));
            for m in &c.methods {
                let params = vec!["void *"; 1 + m.formals.len()].join(", ");
                self.out.push_str(&format!(
                    "    void *(*m_{})({});\n", m.name, params));
            }
            self.out.push_str("};\n");
        }
        self.out.push('\n');

        // ---- Prototypes: method implementations and constructors ----
        for c in &info.classes {
            for m in c.methods.iter().filter(|m| m.impl_class == c.name) {
                let params = vec!["void *"; 1 + m.formals.len()].join(", ");
                self.out.push_str(&format!(
                    "void *m_{}_{}({});\n", c.name, m.name, params));
            }
            self.out.push_str(&format!("void *cool_new_{}(void);\n", c.name));
        }
        self.out.push('\n');

        // ---- Class tables ----
        let names: Vec<String> = info.classes.iter()
            .map(|c| format!("\"{}\"", c.name)).collect();
        self.out.push_str(&format!(
            "static const char *cool_class_names[] = {{ {} }};\n",
            names.join(", ")));
        let parents: Vec<String> = info.classes.iter()
            .map(|c| match &c.parent {
                Some(p) => self.tag(p).to_string(),
                None => "-1".to_string(),
            }).collect();
        self.out.push_str(&format!(
            "static const int cool_class_parents[] = {{ {} }};\n",
            parents.join(", ")));
        let sizes: Vec<String> = info.classes.iter()
            .map(|c| format!("sizeof(struct CObj_{})", c.name)).collect();
        self.out.push_str(&format!(
            "static const unsigned long cool_class_sizes[] = {{ {} }};\n",
            sizes.join(", ")));
        let ctors: Vec<String> = info.classes.iter()
            .map(|c| format!("cool_new_{}", c.name)).collect();
        self.out.push_str(
            "typedef void *(*cool_ctor_fn)(void);\n");
        self.out.push_str(&format!(
            "static const cool_ctor_fn cool_ctor_table[] = {{ {} }};\n",
            ctors.join(", ")));
        self.out.push('\n');

        // ---- Runtime functions (basic classes + helpers) ----
        self.out.push_str(RUNTIME_FNS);
        self.out.push('\n');

        // ---- Garbage collector (only in --cool-gc mode) ----
        // Emitted after the runtime functions because it uses their
        // static output helpers (cool_write_str / cool_write_long).
        if self.gc {
            self.out.push_str(GC_FNS);
            self.out.push('\n');
        }

        // ---- User class vtables ----
        for c in info.classes.iter().filter(|c| !c.builtin) {
            let fields: Vec<String> = c.methods.iter()
                .map(|m| format!("m_{}_{}", m.impl_class, m.name)).collect();
            self.out.push_str(&format!(
                "const struct CVT_{} cool_vt_{} = {{ {} }};\n",
                c.name, c.name, fields.join(", ")));
        }
        self.out.push('\n');

        // ---- User class constructors and method bodies ----
        for c in info.classes.iter().filter(|c| !c.builtin) {
            self.gen_constructor(c);
        }
        for c in info.classes.iter().filter(|c| !c.builtin) {
            for m in &c.own_methods {
                self.gen_method(c, m);
            }
        }

        // ---- Entry point ----
        let main_impl = info.get("Main").unwrap()
            .method("main").unwrap().impl_class.clone();
        if self.gc {
            // Capture the stack base (address of a local in main's frame,
            // the highest frame the program uses) before allocating the
            // Main object, and print GC stats at exit if requested.
            self.out.push_str(&format!(
                "int main(void) {{\n    long cool_stack_marker;\n    \
                 cool_gc_init(&cool_stack_marker);\n    \
                 void *obj = cool_new_Main();\n    \
                 (void)m_{}_main(obj);\n    \
                 cool_gc_print_stats();\n    return 0;\n}}\n", main_impl));
        } else {
            self.out.push_str(&format!(
                "int main(void) {{\n    void *obj = cool_new_Main();\n    \
                 (void)m_{}_main(obj);\n    return 0;\n}}\n", main_impl));
        }
    }

    fn gen_constructor(&mut self, c: &ClassInfo) {
        self.out.push_str(&format!(
            "void *cool_new_{}(void) {{\n", c.name));
        self.out.push_str(&format!(
            "    struct CObj_{0} *obj = (struct CObj_{0} *)cool_alloc(\n        \
             sizeof(struct CObj_{0}), &cool_vt_{0}, TAG_{0});\n", c.name));
        self.out.push_str("    void *self = (void *)obj;\n");
        // Defaults first: an initializer may read any attribute.
        for a in &c.attrs {
            self.out.push_str(&format!(
                "    obj->a_{} = {};\n", a.name, default_value(&a.ty)));
        }
        // Then initializers, in declaration order (parents first).
        let mut gen = ExprGen::new(self.info, &c.name);
        for a in &c.attrs {
            if let Some(init) = &a.init {
                let t = gen.fresh();
                self.out.push_str(&format!("    void *{} = 0;\n", t));
                let mut body = String::new();
                gen.gen_expr(init, &t, &mut body);
                for line in body.lines() {
                    self.out.push_str("    ");
                    self.out.push_str(line);
                    self.out.push('\n');
                }
                self.out.push_str(&format!("    obj->a_{} = {};\n", a.name, t));
            }
        }
        self.out.push_str("    return (void *)obj;\n}\n\n");
    }

    fn gen_method(&mut self, c: &ClassInfo, m: &Method) {
        let mut params = String::from("void *self");
        for f in &m.formals {
            params.push_str(&format!(", void *v_{}", f.name));
        }
        self.out.push_str(&format!(
            "void *m_{}_{}({}) {{\n", c.name, m.name, params));
        self.out.push_str("    void *cool_ret = 0;\n");
        let mut gen = ExprGen::new(self.info, &c.name);
        gen.push_scope(m.formals.iter()
            .map(|f| (f.name.clone(), f.ty.clone())).collect());
        let mut body = String::new();
        gen.gen_expr(&m.body, "cool_ret", &mut body);
        for line in body.lines() {
            self.out.push_str("    ");
            self.out.push_str(line);
            self.out.push('\n');
        }
        self.out.push_str("    return cool_ret;\n}\n\n");
    }
}

fn default_value(ty: &TypeName) -> &'static str {
    match ty {
        TypeName::Class(n) if n == "Int" => "cool_box_int(0)",
        TypeName::Class(n) if n == "Bool" => "cool_box_bool(0)",
        TypeName::Class(n) if n == "String" => "cool_box_string(\"\", 0)",
        _ => "0",
    }
}

fn c_escape(s: &str) -> String {
    let mut out = String::new();
    for b in s.bytes() {
        match b {
            b'"' => out.push_str("\\\""),
            b'\\' => out.push_str("\\\\"),
            b'\n' => out.push_str("\\n"),
            b'\t' => out.push_str("\\t"),
            b'\r' => out.push_str("\\r"),
            0x20..=0x7e => out.push(b as char),
            _ => out.push_str(&format!("\\{:03o}", b)),
        }
    }
    out
}

/// Per-function expression compiler. Emits statements that assign the
/// expression's value into a named destination variable.
struct ExprGen<'a> {
    info: &'a ProgramInfo,
    cur_class: String,
    scopes: Vec<HashMap<String, TypeName>>,
    tmp: usize,
}

impl<'a> ExprGen<'a> {
    fn new(info: &'a ProgramInfo, cur_class: &str) -> Self {
        ExprGen {
            info,
            cur_class: cur_class.to_string(),
            scopes: Vec::new(),
            tmp: 0,
        }
    }

    fn fresh(&mut self) -> String {
        let n = self.tmp;
        self.tmp += 1;
        format!("ctmp{}", n)
    }

    fn push_scope(&mut self, scope: HashMap<String, TypeName>) {
        self.scopes.push(scope);
    }

    fn is_local(&self, name: &str) -> bool {
        self.scopes.iter().rev().any(|s| s.contains_key(name))
    }

    fn lookup_type(&self, name: &str) -> Option<TypeName> {
        for s in self.scopes.iter().rev() {
            if let Some(t) = s.get(name) {
                return Some(t.clone());
            }
        }
        self.info.get(&self.cur_class)
            .and_then(|c| c.attr(name))
            .map(|a| a.ty.clone())
    }

    fn resolve(&self, t: &TypeName) -> String {
        match t {
            TypeName::SelfType => self.cur_class.clone(),
            TypeName::Class(n) => n.clone(),
        }
    }

    /// Static type of an expression (the program has already been checked,
    /// so this inference can assume validity and fall back to Object).
    fn infer(&self, e: &Expr) -> TypeName {
        let cls = |n: &str| TypeName::Class(n.to_string());
        match &e.kind {
            ExprKind::IntLit(_) => cls("Int"),
            ExprKind::StrLit(_) => cls("String"),
            ExprKind::BoolLit(_) => cls("Bool"),
            ExprKind::SelfId => TypeName::SelfType,
            ExprKind::Id(n) => self.lookup_type(n).unwrap_or_else(|| cls("Object")),
            ExprKind::Assign(n, _) => {
                self.lookup_type(n).unwrap_or_else(|| cls("Object"))
            }
            ExprKind::Dispatch(recv, m, _) => {
                let rt = match recv {
                    Some(r) => self.infer(r),
                    None => TypeName::SelfType,
                };
                self.dispatch_result(&rt, None, m)
            }
            ExprKind::StaticDispatch(recv, ty, m, _) => {
                let rt = self.infer(recv);
                self.dispatch_result(&rt, Some(ty), m)
            }
            ExprKind::If(_, t, el) => {
                let tt = self.infer(t);
                let et = self.infer(el);
                self.info.lub(&tt, &et, &self.cur_class)
            }
            ExprKind::While(_, _) => cls("Object"),
            ExprKind::Block(es) => es.last()
                .map(|e| self.infer(e)).unwrap_or_else(|| cls("Object")),
            ExprKind::Let(_, body) => self.infer(body),
            ExprKind::Case(_, branches) => {
                let mut result: Option<TypeName> = None;
                for b in branches {
                    let t = self.infer(&b.body);
                    result = Some(match result {
                        None => t,
                        Some(p) => self.info.lub(&p, &t, &self.cur_class),
                    });
                }
                result.unwrap_or_else(|| cls("Object"))
            }
            ExprKind::New(t) => t.clone(),
            ExprKind::IsVoid(_) => cls("Bool"),
            ExprKind::Neg(_) => cls("Int"),
            ExprKind::Not(_) => cls("Bool"),
            ExprKind::Add(..) | ExprKind::Sub(..) | ExprKind::Mul(..)
            | ExprKind::Div(..) => cls("Int"),
            ExprKind::Lt(..) | ExprKind::Le(..) | ExprKind::Eq(..) => cls("Bool"),
        }
    }

    fn dispatch_result(&self, recv_ty: &TypeName, static_ty: Option<&str>,
                       method: &str) -> TypeName {
        let lookup = match static_ty {
            Some(t) => t.to_string(),
            None => self.resolve(recv_ty),
        };
        if let Some(sig) = self.info.get(&lookup).and_then(|c| c.method(method)) {
            if sig.ret.is_self_type() {
                return recv_ty.clone();
            }
            return sig.ret.clone();
        }
        TypeName::Class("Object".to_string())
    }

    fn depth(&self, class: &str) -> usize {
        let mut d = 0;
        let mut cur = class.to_string();
        while let Some(p) = self.info.get(&cur).and_then(|c| c.parent.clone()) {
            d += 1;
            cur = p;
        }
        d
    }

    fn gen_expr(&mut self, e: &Expr, dst: &str, out: &mut String) {
        match &e.kind {
            ExprKind::IntLit(v) => {
                out.push_str(&format!("{} = cool_box_int({});\n", dst, v));
            }
            ExprKind::StrLit(s) => {
                out.push_str(&format!(
                    "{} = cool_box_string(\"{}\", {});\n",
                    dst, c_escape(s), s.len()));
            }
            ExprKind::BoolLit(b) => {
                out.push_str(&format!(
                    "{} = cool_box_bool({});\n", dst, if *b { 1 } else { 0 }));
            }
            ExprKind::SelfId => {
                out.push_str(&format!("{} = self;\n", dst));
            }
            ExprKind::Id(name) => {
                if self.is_local(name) {
                    out.push_str(&format!("{} = v_{};\n", dst, name));
                } else {
                    out.push_str(&format!(
                        "{} = ((struct CObj_{} *)self)->a_{};\n",
                        dst, self.cur_class, name));
                }
            }
            ExprKind::Assign(name, value) => {
                let t = self.fresh();
                out.push_str(&format!("void *{} = 0;\n", t));
                self.gen_expr(value, &t, out);
                if self.is_local(name) {
                    out.push_str(&format!("v_{} = {};\n", name, t));
                } else {
                    out.push_str(&format!(
                        "((struct CObj_{} *)self)->a_{} = {};\n",
                        self.cur_class, name, t));
                }
                out.push_str(&format!("{} = {};\n", dst, t));
            }
            ExprKind::Dispatch(recv, method, args) => {
                let (tr, recv_ty) = match recv {
                    Some(r) => {
                        let tr = self.fresh();
                        out.push_str(&format!("void *{} = 0;\n", tr));
                        self.gen_expr(r, &tr, out);
                        (tr, self.infer(r))
                    }
                    None => ("self".to_string(), TypeName::SelfType),
                };
                out.push_str(&format!(
                    "if (!{0}) cool_dispatch_void({1});\n", tr, e.line));
                let mut arg_vars = Vec::new();
                for a in args {
                    let ta = self.fresh();
                    out.push_str(&format!("void *{} = 0;\n", ta));
                    self.gen_expr(a, &ta, out);
                    arg_vars.push(ta);
                }
                let rt = self.resolve(&recv_ty);
                let mut call = format!(
                    "((const struct CVT_{} *)((CoolHeader *){})->vt)->m_{}({}",
                    rt, tr, method, tr);
                for a in &arg_vars {
                    call.push_str(&format!(", {}", a));
                }
                call.push_str(")");
                out.push_str(&format!("{} = {};\n", dst, call));
            }
            ExprKind::StaticDispatch(recv, ty, method, args) => {
                let tr = self.fresh();
                out.push_str(&format!("void *{} = 0;\n", tr));
                self.gen_expr(recv, &tr, out);
                out.push_str(&format!(
                    "if (!{0}) cool_dispatch_void({1});\n", tr, e.line));
                let mut arg_vars = Vec::new();
                for a in args {
                    let ta = self.fresh();
                    out.push_str(&format!("void *{} = 0;\n", ta));
                    self.gen_expr(a, &ta, out);
                    arg_vars.push(ta);
                }
                let impl_class = self.info.get(ty)
                    .and_then(|c| c.method(method))
                    .map(|m| m.impl_class.clone())
                    .unwrap_or_else(|| ty.clone());
                let mut call = format!("m_{}_{}({}", impl_class, method, tr);
                for a in &arg_vars {
                    call.push_str(&format!(", {}", a));
                }
                call.push_str(")");
                out.push_str(&format!("{} = {};\n", dst, call));
            }
            ExprKind::If(cond, then, els) => {
                let tc = self.fresh();
                out.push_str(&format!("void *{} = 0;\n", tc));
                self.gen_expr(cond, &tc, out);
                out.push_str(&format!("if (cool_unbox_bool({})) {{\n", tc));
                self.gen_expr(then, dst, out);
                out.push_str("} else {\n");
                self.gen_expr(els, dst, out);
                out.push_str("}\n");
            }
            ExprKind::While(cond, body) => {
                out.push_str("while (1) {\n");
                let tc = self.fresh();
                out.push_str(&format!("void *{} = 0;\n", tc));
                self.gen_expr(cond, &tc, out);
                out.push_str(&format!(
                    "if (!cool_unbox_bool({})) break;\n", tc));
                let tb = self.fresh();
                out.push_str(&format!("void *{} = 0;\n", tb));
                self.gen_expr(body, &tb, out);
                out.push_str("}\n");
                out.push_str(&format!("{} = 0;\n", dst));
            }
            ExprKind::Block(exprs) => {
                for (i, sub) in exprs.iter().enumerate() {
                    if i + 1 == exprs.len() {
                        self.gen_expr(sub, dst, out);
                    } else {
                        let t = self.fresh();
                        out.push_str(&format!("void *{} = 0;\n", t));
                        self.gen_expr(sub, &t, out);
                    }
                }
            }
            ExprKind::Let(bindings, body) => {
                out.push_str("{\n");
                self.push_scope(HashMap::new());
                for b in bindings {
                    let tv = self.fresh();
                    out.push_str(&format!("void *{} = 0;\n", tv));
                    match &b.init {
                        Some(init) => self.gen_expr(init, &tv, out),
                        None => {
                            // No initializer: COOL default value for the
                            // declared type (0 / false / "" / void).
                            out.push_str(&format!(
                                "{} = {};\n", tv, default_value(&b.ty)));
                        }
                    }
                    out.push_str(&format!("void *v_{} = {};\n", b.name, tv));
                    self.scopes.last_mut().unwrap()
                        .insert(b.name.clone(), b.ty.clone());
                }
                self.gen_expr(body, dst, out);
                self.scopes.pop();
                out.push_str("}\n");
            }
            ExprKind::Case(scrut, branches) => {
                let ts = self.fresh();
                out.push_str(&format!("void *{} = 0;\n", ts));
                self.gen_expr(scrut, &ts, out);
                out.push_str(&format!(
                    "if (!{0}) cool_case_void({1});\n", ts, e.line));
                let ttag = self.fresh();
                out.push_str(&format!(
                    "int {} = ((CoolHeader *){})->tag;\n", ttag, ts));
                // Closest match first: sort branches by class depth,
                // deepest (most specific) first.
                let mut order: Vec<&CaseBranch> = branches.iter().collect();
                order.sort_by_key(|b| {
                    std::cmp::Reverse(self.depth(&b.ty.display()))
                });
                out.push_str("{\n");
                for (i, b) in order.iter().enumerate() {
                    let btag = self.info.classes.iter()
                        .position(|c| c.name == b.ty.display()).unwrap();
                    out.push_str(&format!(
                        "{}if (cool_is_subclass_tag({}, {})) {{\n",
                        if i == 0 { "" } else { "} else " }, ttag, btag));
                    out.push_str(&format!("void *v_{} = {};\n", b.name, ts));
                    self.push_scope(HashMap::from([(
                        b.name.clone(), b.ty.clone())]));
                    self.gen_expr(&b.body, dst, out);
                    self.scopes.pop();
                }
                out.push_str(&format!(
                    "}} else {{ cool_case_no_match({}); }}\n", e.line));
                out.push_str("}\n");
            }
            ExprKind::New(ty) => match ty {
                TypeName::Class(n) => {
                    out.push_str(&format!("{} = cool_new_{}();\n", dst, n));
                }
                TypeName::SelfType => {
                    out.push_str(&format!(
                        "{} = cool_new_by_tag(((CoolHeader *)self)->tag);\n",
                        dst));
                }
            },
            ExprKind::IsVoid(sub) => {
                let t = self.fresh();
                out.push_str(&format!("void *{} = 0;\n", t));
                self.gen_expr(sub, &t, out);
                out.push_str(&format!(
                    "{} = cool_box_bool({} == 0);\n", dst, t));
            }
            ExprKind::Neg(sub) => {
                let t = self.fresh();
                out.push_str(&format!("void *{} = 0;\n", t));
                self.gen_expr(sub, &t, out);
                out.push_str(&format!(
                    "{} = cool_box_int(-cool_unbox_int({}));\n", dst, t));
            }
            ExprKind::Not(sub) => {
                let t = self.fresh();
                out.push_str(&format!("void *{} = 0;\n", t));
                self.gen_expr(sub, &t, out);
                out.push_str(&format!(
                    "{} = cool_box_bool(!cool_unbox_bool({}));\n", dst, t));
            }
            ExprKind::Add(l, r) => self.gen_arith(l, r, "+", dst, out),
            ExprKind::Sub(l, r) => self.gen_arith(l, r, "-", dst, out),
            ExprKind::Mul(l, r) => self.gen_arith(l, r, "*", dst, out),
            ExprKind::Div(l, r) => {
                let (tl, tr) = self.gen_pair(l, r, out);
                out.push_str(&format!(
                    "{} = cool_div({}, {}, {});\n", dst, tl, tr, e.line));
            }
            ExprKind::Lt(l, r) => self.gen_cmp(l, r, "<", dst, out),
            ExprKind::Le(l, r) => self.gen_cmp(l, r, "<=", dst, out),
            ExprKind::Eq(l, r) => {
                let (tl, tr) = self.gen_pair(l, r, out);
                out.push_str(&format!("{} = cool_eq({}, {});\n", dst, tl, tr));
            }
        }
    }

    fn gen_pair(&mut self, l: &Expr, r: &Expr, out: &mut String)
                -> (String, String) {
        let tl = self.fresh();
        out.push_str(&format!("void *{} = 0;\n", tl));
        self.gen_expr(l, &tl, out);
        let tr = self.fresh();
        out.push_str(&format!("void *{} = 0;\n", tr));
        self.gen_expr(r, &tr, out);
        (tl, tr)
    }

    fn gen_arith(&mut self, l: &Expr, r: &Expr, op: &str, dst: &str,
                 out: &mut String) {
        let (tl, tr) = self.gen_pair(l, r, out);
        out.push_str(&format!(
            "{} = cool_box_int(cool_unbox_int({}) {} cool_unbox_int({}));\n",
            dst, tl, op, tr));
    }

    fn gen_cmp(&mut self, l: &Expr, r: &Expr, op: &str, dst: &str,
               out: &mut String) {
        let (tl, tr) = self.gen_pair(l, r, out);
        out.push_str(&format!(
            "{} = cool_box_bool(cool_unbox_int({}) {} cool_unbox_int({}));\n",
            dst, tl, op, tr));
    }
}
