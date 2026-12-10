//! AST for the COOL (Classroom Object-Oriented Language) frontend.
//!
//! Mirrors the COOL grammar from the Stanford CS143 / COOL Reference Manual:
//! a program is a list of classes; a class has features (methods and
//! attributes); expressions cover the full core language.

/// A type name as written in the source. `SELF_TYPE` is kept distinct from an
/// ordinary class name because its meaning depends on the enclosing class.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum TypeName {
    Class(String),
    SelfType,
}

impl TypeName {
    pub fn display(&self) -> String {
        match self {
            TypeName::Class(n) => n.clone(),
            TypeName::SelfType => "SELF_TYPE".to_string(),
        }
    }
    pub fn is_self_type(&self) -> bool {
        matches!(self, TypeName::SelfType)
    }
}

#[derive(Debug, Clone)]
pub struct Program {
    pub classes: Vec<Class>,
}

#[derive(Debug, Clone)]
pub struct Class {
    pub name: String,
    pub parent: Option<String>,
    pub features: Vec<Feature>,
    pub line: usize,
}

#[derive(Debug, Clone)]
pub enum Feature {
    Method(Method),
    Attr(Attr),
}

#[derive(Debug, Clone)]
pub struct Formal {
    pub name: String,
    pub ty: TypeName,
    pub line: usize,
}

#[derive(Debug, Clone)]
pub struct Method {
    pub name: String,
    pub formals: Vec<Formal>,
    pub return_type: TypeName,
    pub body: Expr,
    pub line: usize,
}

#[derive(Debug, Clone)]
pub struct Attr {
    pub name: String,
    pub ty: TypeName,
    pub init: Option<Expr>,
    pub line: usize,
}

#[derive(Debug, Clone)]
pub struct Expr {
    pub kind: ExprKind,
    pub line: usize,
}

impl Expr {
    pub fn new(kind: ExprKind, line: usize) -> Self {
        Expr { kind, line }
    }
}

#[derive(Debug, Clone)]
pub enum ExprKind {
    IntLit(i64),
    StrLit(String),
    BoolLit(bool),
    Id(String),
    SelfId,
    Assign(String, Box<Expr>),
    /// receiver.method(args); receiver == None means self-dispatch.
    Dispatch(Option<Box<Expr>>, String, Vec<Expr>),
    /// receiver@Type.method(args)
    StaticDispatch(Box<Expr>, String, String, Vec<Expr>),
    If(Box<Expr>, Box<Expr>, Box<Expr>),
    While(Box<Expr>, Box<Expr>),
    Block(Vec<Expr>),
    Let(Vec<LetBinding>, Box<Expr>),
    Case(Box<Expr>, Vec<CaseBranch>),
    New(TypeName),
    IsVoid(Box<Expr>),
    Neg(Box<Expr>), // ~
    Not(Box<Expr>),
    Add(Box<Expr>, Box<Expr>),
    Sub(Box<Expr>, Box<Expr>),
    Mul(Box<Expr>, Box<Expr>),
    Div(Box<Expr>, Box<Expr>),
    Lt(Box<Expr>, Box<Expr>),
    Le(Box<Expr>, Box<Expr>),
    Eq(Box<Expr>, Box<Expr>),
}

#[derive(Debug, Clone)]
pub struct LetBinding {
    pub name: String,
    pub ty: TypeName,
    pub init: Option<Expr>,
    pub line: usize,
}

#[derive(Debug, Clone)]
pub struct CaseBranch {
    pub name: String,
    pub ty: TypeName,
    pub body: Expr,
    pub line: usize,
}
