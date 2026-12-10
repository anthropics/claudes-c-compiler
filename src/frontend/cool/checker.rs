//! Semantic analysis for COOL.
//!
//! Builds the class graph (inheritance), attribute and method environments,
//! and type-checks every method body and attribute initializer against the
//! COOL typing rules, including:
//! - conformance (subtyping) with the manual's SELF_TYPE rules:
//!   SELF_TYPE <= SELF_TYPE, SELF_TYPE_C <= T iff C <= T, and no class
//!   conforms to SELF_TYPE;
//! - method override checks (formal types invariant, return type may narrow
//!   by conformance);
//! - attributes may not be redefined in a subclass; `self` may not be bound
//!   or assigned; formal parameters and attributes may not have type
//!   SELF_TYPE;
//! - a `Main` class with a parameterless `main` method must exist.
//!
//! The resulting `ProgramInfo` (flattened attribute lists and vtable-ordered
//! method lists per class) is shared with code generation.

use std::collections::{HashMap, HashSet};

use super::ast::*;
use super::CoolError;

#[derive(Debug, Clone)]
pub struct MethodInfo {
    pub name: String,
    pub formals: Vec<TypeName>,
    pub ret: TypeName,
    /// Class whose implementation is used (the class that defined the
    /// most-derived version of this method visible from this class).
    pub impl_class: String,
}

#[derive(Debug, Clone)]
pub struct AttrInfo {
    pub name: String,
    pub ty: TypeName,
    pub init: Option<Expr>,
    pub defined_in: String,
}

#[derive(Debug, Clone)]
pub struct ClassInfo {
    pub name: String,
    pub parent: Option<String>,
    pub builtin: bool,
    /// All attributes (inherited first, then own), in layout order.
    pub attrs: Vec<AttrInfo>,
    /// All methods (inherited first, then own), in vtable order.
    pub methods: Vec<MethodInfo>,
    /// Methods defined directly in this class (user classes only).
    pub own_methods: Vec<Method>,
}

impl ClassInfo {
    pub fn method(&self, name: &str) -> Option<&MethodInfo> {
        self.methods.iter().find(|m| m.name == name)
    }
    pub fn attr(&self, name: &str) -> Option<&AttrInfo> {
        self.attrs.iter().find(|a| a.name == name)
    }
}

#[derive(Debug, Clone)]
pub struct ProgramInfo {
    pub classes: Vec<ClassInfo>,
    index: HashMap<String, usize>,
}

impl ProgramInfo {
    pub fn get(&self, name: &str) -> Option<&ClassInfo> {
        self.index.get(name).map(|&i| &self.classes[i])
    }
    pub fn contains(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }
    /// Class-level conformance: is `a` a subclass of (or equal to) `b`?
    pub fn is_subclass(&self, a: &str, b: &str) -> bool {
        let mut cur = a.to_string();
        loop {
            if cur == b {
                return true;
            }
            match self.get(&cur).and_then(|c| c.parent.clone()) {
                Some(p) => cur = p,
                None => return false,
            }
        }
    }
    /// Full conformance with SELF_TYPE, evaluated in class `cur_class`.
    pub fn conforms(&self, a: &TypeName, b: &TypeName, cur_class: &str) -> bool {
        use TypeName::*;
        match (a, b) {
            (SelfType, SelfType) => true,
            (SelfType, Class(t)) => self.is_subclass(cur_class, t),
            (Class(_), SelfType) => false,
            (Class(x), Class(y)) => self.is_subclass(x, y),
        }
    }
    /// Least upper bound of two types (SELF_TYPE is resolved against
    /// `cur_class`, except that SELF_TYPE lub SELF_TYPE is SELF_TYPE).
    pub fn lub(&self, a: &TypeName, b: &TypeName, cur_class: &str) -> TypeName {
        if a.is_self_type() && b.is_self_type() {
            return TypeName::SelfType;
        }
        let ca = match a {
            TypeName::SelfType => cur_class.to_string(),
            TypeName::Class(n) => n.clone(),
        };
        let cb = match b {
            TypeName::SelfType => cur_class.to_string(),
            TypeName::Class(n) => n.clone(),
        };
        // Ancestors of ca (including ca itself).
        let mut ancestors: HashSet<String> = HashSet::new();
        let mut cur = ca.clone();
        loop {
            ancestors.insert(cur.clone());
            match self.get(&cur).and_then(|c| c.parent.clone()) {
                Some(p) => cur = p,
                None => break,
            }
        }
        let mut cur = cb;
        loop {
            if ancestors.contains(&cur) {
                return TypeName::Class(cur);
            }
            match self.get(&cur).and_then(|c| c.parent.clone()) {
                Some(p) => cur = p,
                None => return TypeName::Class("Object".to_string()),
            }
        }
    }
}

const BASIC_CLASSES: [&str; 5] = ["Object", "IO", "Int", "Bool", "String"];

fn builtin_info() -> Vec<ClassInfo> {
    fn mi(name: &str, formals: &[(&str, &str)], ret: TypeName, impl_class: &str) -> MethodInfo {
        MethodInfo {
            name: name.to_string(),
            formals: formals
                .iter()
                .map(|(_, t)| TypeName::Class(t.to_string()))
                .collect(),
            ret,
            impl_class: impl_class.to_string(),
        }
    }
    let st = TypeName::SelfType;
    let obj_methods = vec![
        mi("abort", &[], TypeName::Class("Object".into()), "Object"),
        mi("type_name", &[], TypeName::Class("String".into()), "Object"),
        mi("copy", &[], st.clone(), "Object"),
    ];
    let mut io_methods = obj_methods.clone();
    io_methods.extend([
        mi("out_string", &[("x", "String")], st.clone(), "IO"),
        mi("out_int", &[("x", "Int")], st.clone(), "IO"),
        mi("in_string", &[], TypeName::Class("String".into()), "IO"),
        mi("in_int", &[], TypeName::Class("Int".into()), "IO"),
        // Extension beyond the CS143 IO class (documented in COOL.md).
        mi("out_bool", &[("x", "Bool")], st.clone(), "IO"),
    ]);
    let mut string_methods = obj_methods.clone();
    string_methods.extend([
        mi("length", &[], TypeName::Class("Int".into()), "String"),
        mi("concat", &[("s", "String")], TypeName::Class("String".into()), "String"),
        mi("substr", &[("i", "Int"), ("l", "Int")],
           TypeName::Class("String".into()), "String"),
    ]);
    let mk = |name: &str, parent: Option<&str>, methods: Vec<MethodInfo>| ClassInfo {
        name: name.to_string(),
        parent: parent.map(|s| s.to_string()),
        builtin: true,
        attrs: Vec::new(),
        methods,
        own_methods: Vec::new(),
    };
    vec![
        mk("Object", None, obj_methods.clone()),
        mk("IO", Some("Object"), io_methods),
        mk("Int", Some("Object"), obj_methods.clone()),
        mk("Bool", Some("Object"), obj_methods.clone()),
        mk("String", Some("Object"), string_methods),
    ]
}

pub fn check_program(program: &Program, file: &str) -> Result<ProgramInfo, CoolError> {
    let err = |line: usize, msg: String| CoolError::new(file, line, msg);

    // ---- Pass 1: collect user classes, reject redefinitions/duplicates. ----
    let mut user_names: HashSet<String> = HashSet::new();
    for class in &program.classes {
        if BASIC_CLASSES.contains(&class.name.as_str()) || class.name == "SELF_TYPE" {
            return Err(err(class.line, format!(
                "class {} may not be redefined", class.name)));
        }
        if !user_names.insert(class.name.clone()) {
            return Err(err(class.line, format!(
                "class {} is defined more than once", class.name)));
        }
    }

    // Seed with the basic classes.
    let mut classes: Vec<ClassInfo> = builtin_info();
    let mut index: HashMap<String, usize> = HashMap::new();
    for (i, c) in classes.iter().enumerate() {
        index.insert(c.name.clone(), i);
    }
    for class in &program.classes {
        index.insert(class.name.clone(), classes.len());
        classes.push(ClassInfo {
            name: class.name.clone(),
            parent: Some(class.parent.clone().unwrap_or_else(|| "Object".to_string())),
            builtin: false,
            attrs: Vec::new(),
            methods: Vec::new(),
            own_methods: class.features.iter().filter_map(|f| match f {
                Feature::Method(m) => Some(m.clone()),
                _ => None,
            }).collect(),
        });
    }
    let mut info = ProgramInfo { classes, index };

    // ---- Pass 2: validate parents and inheritance cycles. ----
    for class in &program.classes {
        let parent = class.parent.clone().unwrap_or_else(|| "Object".to_string());
        if !info.contains(&parent) {
            return Err(err(class.line, format!(
                "class {} inherits from undefined class {}", class.name, parent)));
        }
        if ["Int", "String", "Bool", "SELF_TYPE"].contains(&parent.as_str()) {
            return Err(err(class.line, format!(
                "class {} may not inherit from {}", class.name, parent)));
        }
    }
    for class in &program.classes {
        let mut seen: HashSet<String> = HashSet::new();
        let mut cur = class.name.clone();
        while let Some(p) = info.get(&cur).and_then(|c| c.parent.clone()) {
            if !seen.insert(p.clone()) {
                return Err(err(class.line, format!(
                    "inheritance cycle involving class {}", p)));
            }
            cur = p;
        }
    }

    // ---- Pass 3: build flattened attribute/method tables (top-down). ----
    // Process classes in an order where parents come before children.
    let mut order: Vec<String> = Vec::new();
    let mut remaining: Vec<String> = program.classes.iter().map(|c| c.name.clone()).collect();
    while !remaining.is_empty() {
        let mut progressed = false;
        let mut i = 0;
        while i < remaining.len() {
            let parent = info.get(&remaining[i]).and_then(|c| c.parent.clone());
            let ready = match &parent {
                None => true,
                Some(p) => BASIC_CLASSES.contains(&p.as_str()) || order.contains(p),
            };
            if ready {
                order.push(remaining.remove(i));
                progressed = true;
            } else {
                i += 1;
            }
        }
        if !progressed {
            return Err(err(1, "inheritance cycle".to_string()));
        }
    }

    for name in &order {
        let class = program.classes.iter().find(|c| &c.name == name).unwrap();
        let parent_name = info.get(name).and_then(|c| c.parent.clone())
            .unwrap_or_else(|| "Object".to_string());
        let (mut attrs, mut methods) = {
            let p = info.get(&parent_name).unwrap();
            (p.attrs.clone(), p.methods.clone())
        };
        // Attributes.
        for feature in &class.features {
            if let Feature::Attr(attr) = feature {
                if attr.name == "self" {
                    return Err(err(attr.line,
                        "attribute may not be named 'self'".to_string()));
                }
                if attr.ty.is_self_type() {
                    return Err(err(attr.line, format!(
                        "attribute {} may not have type SELF_TYPE", attr.name)));
                }
                if let TypeName::Class(t) = &attr.ty {
                    if !info.contains(t) {
                        return Err(err(attr.line, format!(
                            "attribute {} has undefined type {}", attr.name, t)));
                    }
                }
                if attrs.iter().any(|a: &AttrInfo| a.name == attr.name) {
                    return Err(err(attr.line, format!(
                        "attribute {} is redefined in class {}",
                        attr.name, name)));
                }
                attrs.push(AttrInfo {
                    name: attr.name.clone(),
                    ty: attr.ty.clone(),
                    init: attr.init.clone(),
                    defined_in: name.clone(),
                });
            }
        }
        // Methods.
        for feature in &class.features {
            if let Feature::Method(m) = feature {
                check_type_exists(&info, &m.return_type, m.line, file)?;
                let mut seen_formals: HashSet<&str> = HashSet::new();
                for f in &m.formals {
                    if f.name == "self" {
                        return Err(err(f.line,
                            "formal parameter may not be named 'self'".to_string()));
                    }
                    if f.ty.is_self_type() {
                        return Err(err(f.line, format!(
                            "formal parameter {} may not have type SELF_TYPE",
                            f.name)));
                    }
                    check_type_exists(&info, &f.ty, f.line, file)?;
                    if !seen_formals.insert(f.name.as_str()) {
                        return Err(err(f.line, format!(
                            "formal parameter {} is multiply defined", f.name)));
                    }
                }
                if let Some(pos) = methods.iter().position(|x| x.name == m.name) {
                    // Override: formals invariant, return type conforms.
                    let old = methods[pos].clone();
                    let new_formals: Vec<TypeName> =
                        m.formals.iter().map(|f| f.ty.clone()).collect();
                    if old.formals != new_formals {
                        return Err(err(m.line, format!(
                            "method {} in class {} overrides with different \
                             formal parameter types", m.name, name)));
                    }
                    if !info.conforms(&m.return_type, &old.ret, name) {
                        return Err(err(m.line, format!(
                            "method {} in class {} overrides with return type {} \
                             which does not conform to {}",
                            m.name, name, m.return_type.display(),
                            old.ret.display())));
                    }
                    methods[pos] = MethodInfo {
                        name: m.name.clone(),
                        formals: new_formals,
                        ret: m.return_type.clone(),
                        impl_class: name.clone(),
                    };
                } else {
                    methods.push(MethodInfo {
                        name: m.name.clone(),
                        formals: m.formals.iter().map(|f| f.ty.clone()).collect(),
                        ret: m.return_type.clone(),
                        impl_class: name.clone(),
                    });
                }
            }
        }
        let ci = info.get(name).unwrap().clone();
        let idx = info.index[name];
        info.classes[idx] = ClassInfo { attrs, methods, ..ci };
    }

    // ---- Pass 4: Main class with a parameterless main method. ----
    match info.get("Main") {
        None => return Err(err(1, "program has no Main class".to_string())),
        Some(main) => match main.method("main") {
            None => {
                return Err(err(1, "Main class has no main method".to_string()))
            }
            Some(m) if !m.formals.is_empty() => {
                return Err(err(1, "Main.main must take no parameters".to_string()))
            }
            _ => {}
        },
    }

    // ---- Pass 5: type-check attribute initializers and method bodies. ----
    for class in &program.classes {
        let ci = info.get(&class.name).unwrap().clone();
        let attr_env: HashMap<String, TypeName> =
            ci.attrs.iter().map(|a| (a.name.clone(), a.ty.clone())).collect();
        for attr in ci.attrs.iter().filter(|a| a.defined_in == class.name) {
            if let Some(init) = &attr.init {
                let mut scopes: Vec<HashMap<String, TypeName>> = Vec::new();
                let t = check_expr(&info, init, &class.name, &attr_env,
                                   &mut scopes, file)?;
                if !info.conforms(&t, &attr.ty, &class.name) {
                    return Err(err(init.line, format!(
                        "initializer of attribute {} has type {} which does not \
                         conform to declared type {}",
                        attr.name, t.display(), attr.ty.display())));
                }
            }
        }
        for m in &ci.own_methods {
            let mut scopes: Vec<HashMap<String, TypeName>> = vec![m
                .formals
                .iter()
                .map(|f| (f.name.clone(), f.ty.clone()))
                .collect()];
            let t = check_expr(&info, &m.body, &class.name, &attr_env,
                               &mut scopes, file)?;
            if !info.conforms(&t, &m.return_type, &class.name) {
                return Err(err(m.body.line, format!(
                    "method {} in class {} returns {} which does not conform \
                     to declared return type {}",
                    m.name, class.name, t.display(),
                    m.return_type.display())));
            }
        }
    }

    Ok(info)
}

fn check_type_exists(info: &ProgramInfo, ty: &TypeName, line: usize,
                     file: &str) -> Result<(), CoolError> {
    if let TypeName::Class(n) = ty {
        if !info.contains(n) {
            return Err(CoolError::new(file, line, format!("undefined class {}", n)));
        }
    }
    Ok(())
}

type Scopes = Vec<HashMap<String, TypeName>>;

fn lookup(scopes: &Scopes, attrs: &HashMap<String, TypeName>,
          name: &str) -> Option<TypeName> {
    for scope in scopes.iter().rev() {
        if let Some(t) = scope.get(name) {
            return Some(t.clone());
        }
    }
    attrs.get(name).cloned()
}

fn check_expr(
    info: &ProgramInfo,
    e: &Expr,
    cur_class: &str,
    attrs: &HashMap<String, TypeName>,
    scopes: &mut Scopes,
    file: &str,
) -> Result<TypeName, CoolError> {
    let err = |msg: String| CoolError::new(file, e.line, msg);
    let cls = |n: &str| TypeName::Class(n.to_string());
    match &e.kind {
        ExprKind::IntLit(_) => Ok(cls("Int")),
        ExprKind::StrLit(_) => Ok(cls("String")),
        ExprKind::BoolLit(_) => Ok(cls("Bool")),
        ExprKind::SelfId => Ok(TypeName::SelfType),
        ExprKind::Id(name) => lookup(scopes, attrs, name)
            .ok_or_else(|| err(format!("undeclared identifier {}", name))),
        ExprKind::Assign(name, value) => {
            if name == "self" {
                return Err(err("cannot assign to 'self'".to_string()));
            }
            let declared = lookup(scopes, attrs, name).ok_or_else(|| {
                err(format!("assignment to undeclared identifier {}", name))
            })?;
            let t = check_expr(info, value, cur_class, attrs, scopes, file)?;
            if !info.conforms(&t, &declared, cur_class) {
                return Err(err(format!(
                    "type {} of assigned value does not conform to declared \
                     type {} of identifier {}",
                    t.display(), declared.display(), name)));
            }
            Ok(declared)
        }
        ExprKind::Dispatch(receiver, method, args) => {
            let recv_ty = match receiver {
                Some(r) => check_expr(info, r, cur_class, attrs, scopes, file)?,
                None => TypeName::SelfType,
            };
            check_dispatch(info, &recv_ty, None, method, args, cur_class, attrs,
                           scopes, file, e.line)
        }
        ExprKind::StaticDispatch(receiver, ty, method, args) => {
            let recv_ty = check_expr(info, receiver, cur_class, attrs, scopes, file)?;
            if !info.contains(ty) {
                return Err(err(format!("undefined class {} in static dispatch", ty)));
            }
            if !info.conforms(&recv_ty, &TypeName::Class(ty.clone()), cur_class) {
                return Err(err(format!(
                    "expression of type {} does not conform to static dispatch \
                     type {}", recv_ty.display(), ty)));
            }
            check_dispatch(info, &recv_ty, Some(ty.as_str()), method, args,
                           cur_class, attrs, scopes, file, e.line)
        }
        ExprKind::If(cond, then, els) => {
            let ct = check_expr(info, cond, cur_class, attrs, scopes, file)?;
            if ct != cls("Bool") {
                return Err(err("if condition must have type Bool".to_string()));
            }
            let tt = check_expr(info, then, cur_class, attrs, scopes, file)?;
            let et = check_expr(info, els, cur_class, attrs, scopes, file)?;
            Ok(info.lub(&tt, &et, cur_class))
        }
        ExprKind::While(cond, body) => {
            let ct = check_expr(info, cond, cur_class, attrs, scopes, file)?;
            if ct != cls("Bool") {
                return Err(err("while condition must have type Bool".to_string()));
            }
            check_expr(info, body, cur_class, attrs, scopes, file)?;
            Ok(cls("Object"))
        }
        ExprKind::Block(exprs) => {
            let mut t = cls("Object");
            for sub in exprs {
                t = check_expr(info, sub, cur_class, attrs, scopes, file)?;
            }
            Ok(t)
        }
        ExprKind::Let(bindings, body) => {
            scopes.push(HashMap::new());
            let result = (|| {
                for b in bindings {
                    if b.name == "self" {
                        return Err(CoolError::new(file, b.line,
                            "let variable may not be named 'self'".to_string()));
                    }
                    check_type_exists(info, &b.ty, b.line, file)?;
                    if let Some(init) = &b.init {
                        let t = check_expr(info, init, cur_class, attrs, scopes, file)?;
                        if !info.conforms(&t, &b.ty, cur_class) {
                            return Err(CoolError::new(file, b.line, format!(
                                "initializer of let variable {} has type {} \
                                 which does not conform to declared type {}",
                                b.name, t.display(), b.ty.display())));
                        }
                    }
                    scopes.last_mut().unwrap().insert(b.name.clone(), b.ty.clone());
                }
                check_expr(info, body, cur_class, attrs, scopes, file)
            })();
            scopes.pop();
            result
        }
        ExprKind::Case(scrut, branches) => {
            check_expr(info, scrut, cur_class, attrs, scopes, file)?;
            let mut seen_types: HashSet<String> = HashSet::new();
            let mut result: Option<TypeName> = None;
            for b in branches {
                if b.name == "self" {
                    return Err(CoolError::new(file, b.line,
                        "case variable may not be named 'self'".to_string()));
                }
                let bty = match &b.ty {
                    TypeName::SelfType => {
                        return Err(CoolError::new(file, b.line,
                            "case branch type may not be SELF_TYPE".to_string()))
                    }
                    TypeName::Class(n) => {
                        if !info.contains(n) {
                            return Err(CoolError::new(file, b.line, format!(
                                "undefined class {} in case branch", n)));
                        }
                        if !seen_types.insert(n.clone()) {
                            return Err(CoolError::new(file, b.line, format!(
                                "duplicate case branch for type {}", n)));
                        }
                        b.ty.clone()
                    }
                };
                scopes.push(HashMap::from([(b.name.clone(), bty)]));
                let t = check_expr(info, &b.body, cur_class, attrs, scopes, file);
                scopes.pop();
                let t = t?;
                result = Some(match result {
                    None => t,
                    Some(prev) => info.lub(&prev, &t, cur_class),
                });
            }
            Ok(result.unwrap_or_else(|| cls("Object")))
        }
        ExprKind::New(ty) => {
            check_type_exists(info, ty, e.line, file)?;
            Ok(ty.clone())
        }
        ExprKind::IsVoid(sub) => {
            check_expr(info, sub, cur_class, attrs, scopes, file)?;
            Ok(cls("Bool"))
        }
        ExprKind::Neg(sub) => {
            let t = check_expr(info, sub, cur_class, attrs, scopes, file)?;
            if t != cls("Int") {
                return Err(err("argument of '~' must have type Int".to_string()));
            }
            Ok(cls("Int"))
        }
        ExprKind::Not(sub) => {
            let t = check_expr(info, sub, cur_class, attrs, scopes, file)?;
            if t != cls("Bool") {
                return Err(err("argument of 'not' must have type Bool".to_string()));
            }
            Ok(cls("Bool"))
        }
        ExprKind::Add(l, r) | ExprKind::Sub(l, r) | ExprKind::Mul(l, r)
        | ExprKind::Div(l, r) => {
            for side in [l, r] {
                let t = check_expr(info, side, cur_class, attrs, scopes, file)?;
                if t != cls("Int") {
                    return Err(err(
                        "arithmetic operands must have type Int".to_string()));
                }
            }
            Ok(cls("Int"))
        }
        ExprKind::Lt(l, r) | ExprKind::Le(l, r) => {
            for side in [l, r] {
                let t = check_expr(info, side, cur_class, attrs, scopes, file)?;
                if t != cls("Int") {
                    return Err(err(
                        "comparison operands must have type Int".to_string()));
                }
            }
            Ok(cls("Bool"))
        }
        ExprKind::Eq(l, r) => {
            let lt = check_expr(info, l, cur_class, attrs, scopes, file)?;
            let rt = check_expr(info, r, cur_class, attrs, scopes, file)?;
            // If either side is Int/String/Bool, the other must match exactly.
            let resolve = |t: &TypeName| match t {
                TypeName::SelfType => cur_class.to_string(),
                TypeName::Class(n) => n.clone(),
            };
            let (lc, rc) = (resolve(&lt), resolve(&rt));
            for basic in ["Int", "String", "Bool"] {
                if (lc == basic) != (rc == basic) {
                    return Err(err(format!(
                        "cannot compare {} with {} using '='", lc, rc)));
                }
            }
            Ok(cls("Bool"))
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn check_dispatch(
    info: &ProgramInfo,
    recv_ty: &TypeName,
    static_ty: Option<&str>,
    method: &str,
    args: &[Expr],
    cur_class: &str,
    attrs: &HashMap<String, TypeName>,
    scopes: &mut Scopes,
    file: &str,
    line: usize,
) -> Result<TypeName, CoolError> {
    let err = |msg: String| CoolError::new(file, line, msg);
    let lookup_class = match static_ty {
        Some(t) => t.to_string(),
        None => match recv_ty {
            TypeName::SelfType => cur_class.to_string(),
            TypeName::Class(n) => n.clone(),
        },
    };
    let ci = info.get(&lookup_class).ok_or_else(|| {
        err(format!("dispatch on undefined class {}", lookup_class))
    })?;
    let sig = ci.method(method).ok_or_else(|| {
        err(format!("class {} has no method {}", lookup_class, method))
    })?.clone();
    if sig.formals.len() != args.len() {
        return Err(err(format!(
            "method {} expects {} argument(s), got {}",
            method, sig.formals.len(), args.len())));
    }
    for (arg, formal_ty) in args.iter().zip(sig.formals.iter()) {
        let t = check_expr(info, arg, cur_class, attrs, scopes, file)?;
        if !info.conforms(&t, formal_ty, cur_class) {
            return Err(err(format!(
                "argument of type {} does not conform to formal type {} \
                 of method {}", t.display(), formal_ty.display(), method)));
        }
    }
    if sig.ret.is_self_type() {
        // Result type is the (static) type of the receiver expression.
        Ok(recv_ty.clone())
    } else {
        Ok(sig.ret.clone())
    }
}
