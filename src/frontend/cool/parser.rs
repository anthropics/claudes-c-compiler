//! Recursive-descent parser for COOL, producing the AST in `ast.rs`.
//!
//! Operator precedence (loosest to tightest), per the COOL manual:
//!   assignment (`<-`, right-associative, plain identifier target only)
//!   `not`
//!   `<`, `<=`, `=` (non-associative)
//!   `+`, `-`
//!   `*`, `/`
//!   `isvoid` (prefix)
//!   `~` (prefix)
//!   `@` static dispatch, `.` dispatch (postfix, tightest)

use super::ast::*;
use super::lexer::Tok;
use super::CoolError;

pub struct Parser<'a> {
    toks: Vec<super::lexer::Token>,
    pos: usize,
    file: &'a str,
}

impl<'a> Parser<'a> {
    pub fn new(toks: Vec<super::lexer::Token>, file: &'a str) -> Self {
        Parser { toks, pos: 0, file }
    }

    fn cur(&self) -> &Tok {
        &self.toks[self.pos.min(self.toks.len() - 1)].tok
    }

    fn cur_line(&self) -> usize {
        self.toks[self.pos.min(self.toks.len() - 1)].line
    }

    fn peek_at(&self, n: usize) -> &Tok {
        let idx = (self.pos + n).min(self.toks.len() - 1);
        &self.toks[idx].tok
    }

    fn advance(&mut self) -> Tok {
        let t = self.cur().clone();
        if self.pos < self.toks.len() - 1 {
            self.pos += 1;
        }
        t
    }

    fn err(&self, msg: impl Into<String>) -> CoolError {
        CoolError::new(self.file, self.cur_line(), msg)
    }

    fn expect(&mut self, tok: &Tok, what: &str) -> Result<(), CoolError> {
        if self.cur() == tok {
            self.advance();
            Ok(())
        } else {
            Err(self.err(format!("syntax error: expected {}, found {:?}",
                                 what, self.cur())))
        }
    }

    fn parse_type_name(&mut self) -> Result<TypeName, CoolError> {
        match self.advance() {
            Tok::TypeId(name) => Ok(TypeName::Class(name)),
            Tok::SelfType => Ok(TypeName::SelfType),
            other => Err(self.err(format!(
                "syntax error: expected a type name, found {:?}", other))),
        }
    }

    pub fn parse_program(&mut self) -> Result<Program, CoolError> {
        let mut classes = Vec::new();
        while *self.cur() != Tok::Eof {
            classes.push(self.parse_class()?);
            self.expect(&Tok::Semi, "';' after class definition")?;
        }
        if classes.is_empty() {
            return Err(self.err("syntax error: empty program"));
        }
        Ok(Program { classes })
    }

    fn parse_class(&mut self) -> Result<Class, CoolError> {
        let line = self.cur_line();
        self.expect(&Tok::Class, "'class'")?;
        let name = match self.advance() {
            Tok::TypeId(n) => n,
            other => {
                return Err(self.err(format!(
                    "syntax error: expected class name, found {:?}", other)))
            }
        };
        let parent = if *self.cur() == Tok::Inherits {
            self.advance();
            match self.advance() {
                Tok::TypeId(n) => Some(n),
                other => {
                    return Err(self.err(format!(
                        "syntax error: expected parent class name, found {:?}",
                        other)))
                }
            }
        } else {
            None
        };
        self.expect(&Tok::LBrace, "'{'")?;
        let mut features = Vec::new();
        while *self.cur() != Tok::RBrace {
            features.push(self.parse_feature()?);
            self.expect(&Tok::Semi, "';' after feature")?;
        }
        self.expect(&Tok::RBrace, "'}'")?;
        Ok(Class { name, parent, features, line })
    }

    fn parse_feature(&mut self) -> Result<Feature, CoolError> {
        let line = self.cur_line();
        let name = match self.advance() {
            Tok::ObjectId(n) => n,
            other => {
                return Err(self.err(format!(
                    "syntax error: expected feature name, found {:?}", other)))
            }
        };
        if *self.cur() == Tok::LParen {
            // Method
            self.advance();
            let mut formals = Vec::new();
            if *self.cur() != Tok::RParen {
                loop {
                    let fline = self.cur_line();
                    let fname = match self.advance() {
                        Tok::ObjectId(n) => n,
                        other => {
                            return Err(self.err(format!(
                                "syntax error: expected formal parameter name, \
                                 found {:?}", other)))
                        }
                    };
                    self.expect(&Tok::Colon, "':' in formal parameter")?;
                    let ty = self.parse_type_name()?;
                    formals.push(Formal { name: fname, ty, line: fline });
                    if *self.cur() == Tok::Comma {
                        self.advance();
                    } else {
                        break;
                    }
                }
            }
            self.expect(&Tok::RParen, "')'")?;
            self.expect(&Tok::Colon, "':' before return type")?;
            let return_type = self.parse_type_name()?;
            self.expect(&Tok::LBrace, "'{' before method body")?;
            let body = self.parse_expr()?;
            self.expect(&Tok::RBrace, "'}' after method body")?;
            Ok(Feature::Method(Method { name, formals, return_type, body, line }))
        } else {
            // Attribute
            self.expect(&Tok::Colon, "':' in attribute declaration")?;
            let ty = self.parse_type_name()?;
            let init = if *self.cur() == Tok::Assign {
                self.advance();
                Some(self.parse_expr()?)
            } else {
                None
            };
            Ok(Feature::Attr(Attr { name, ty, init, line }))
        }
    }

    /// expr -- full expression, including assignment and `not`.
    pub fn parse_expr(&mut self) -> Result<Expr, CoolError> {
        let line = self.cur_line();
        // Assignment: OBJECTID <- expr (right associative).
        if let Tok::ObjectId(name) = self.cur().clone() {
            if *self.peek_at(1) == Tok::Assign {
                self.advance(); // id
                self.advance(); // <-
                let rhs = self.parse_expr()?;
                return Ok(Expr::new(ExprKind::Assign(name, Box::new(rhs)), line));
            }
        }
        if *self.cur() == Tok::Not {
            self.advance();
            let e = self.parse_expr()?;
            return Ok(Expr::new(ExprKind::Not(Box::new(e)), line));
        }
        self.parse_comparison()
    }

    fn parse_comparison(&mut self) -> Result<Expr, CoolError> {
        let line = self.cur_line();
        let lhs = self.parse_additive()?;
        let kind = match self.cur() {
            Tok::Lt => Some(0),
            Tok::Le => Some(1),
            Tok::Eq => Some(2),
            _ => None,
        };
        if let Some(op) = kind {
            self.advance();
            let rhs = self.parse_additive()?;
            let k = match op {
                0 => ExprKind::Lt(Box::new(lhs), Box::new(rhs)),
                1 => ExprKind::Le(Box::new(lhs), Box::new(rhs)),
                _ => ExprKind::Eq(Box::new(lhs), Box::new(rhs)),
            };
            return Ok(Expr::new(k, line));
        }
        Ok(lhs)
    }

    fn parse_additive(&mut self) -> Result<Expr, CoolError> {
        let mut lhs = self.parse_multiplicative()?;
        loop {
            let line = self.cur_line();
            match self.cur() {
                Tok::Plus => {
                    self.advance();
                    let rhs = self.parse_multiplicative()?;
                    lhs = Expr::new(ExprKind::Add(Box::new(lhs), Box::new(rhs)), line);
                }
                Tok::Minus => {
                    self.advance();
                    let rhs = self.parse_multiplicative()?;
                    lhs = Expr::new(ExprKind::Sub(Box::new(lhs), Box::new(rhs)), line);
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_multiplicative(&mut self) -> Result<Expr, CoolError> {
        let mut lhs = self.parse_unary()?;
        loop {
            let line = self.cur_line();
            match self.cur() {
                Tok::Star => {
                    self.advance();
                    let rhs = self.parse_unary()?;
                    lhs = Expr::new(ExprKind::Mul(Box::new(lhs), Box::new(rhs)), line);
                }
                Tok::Slash => {
                    self.advance();
                    let rhs = self.parse_unary()?;
                    lhs = Expr::new(ExprKind::Div(Box::new(lhs), Box::new(rhs)), line);
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<Expr, CoolError> {
        let line = self.cur_line();
        match self.cur() {
            Tok::IsVoid => {
                self.advance();
                let e = self.parse_unary()?;
                Ok(Expr::new(ExprKind::IsVoid(Box::new(e)), line))
            }
            Tok::Tilde => {
                self.advance();
                let e = self.parse_unary()?;
                Ok(Expr::new(ExprKind::Neg(Box::new(e)), line))
            }
            _ => self.parse_postfix(),
        }
    }

    fn parse_postfix(&mut self) -> Result<Expr, CoolError> {
        let mut e = self.parse_primary()?;
        loop {
            let line = self.cur_line();
            match self.cur() {
                Tok::Dot => {
                    self.advance();
                    let m = self.parse_method_name()?;
                    let args = self.parse_call_args()?;
                    e = Expr::new(
                        ExprKind::Dispatch(Some(Box::new(e)), m, args), line);
                }
                Tok::At => {
                    self.advance();
                    let ty = match self.advance() {
                        Tok::TypeId(n) => n,
                        Tok::SelfType => {
                            return Err(self.err(
                                "syntax error: SELF_TYPE may not be used \
                                 in static dispatch"))
                        }
                        other => {
                            return Err(self.err(format!(
                                "syntax error: expected type after '@', \
                                 found {:?}", other)))
                        }
                    };
                    self.expect(&Tok::Dot, "'.' in static dispatch")?;
                    let m = self.parse_method_name()?;
                    let args = self.parse_call_args()?;
                    e = Expr::new(
                        ExprKind::StaticDispatch(Box::new(e), ty, m, args), line);
                }
                _ => break,
            }
        }
        Ok(e)
    }

    fn parse_method_name(&mut self) -> Result<String, CoolError> {
        match self.advance() {
            Tok::ObjectId(n) => Ok(n),
            other => Err(self.err(format!(
                "syntax error: expected method name, found {:?}", other))),
        }
    }

    fn parse_call_args(&mut self) -> Result<Vec<Expr>, CoolError> {
        self.expect(&Tok::LParen, "'('")?;
        let mut args = Vec::new();
        if *self.cur() != Tok::RParen {
            loop {
                args.push(self.parse_expr()?);
                if *self.cur() == Tok::Comma {
                    self.advance();
                } else {
                    break;
                }
            }
        }
        self.expect(&Tok::RParen, "')'")?;
        Ok(args)
    }

    fn parse_primary(&mut self) -> Result<Expr, CoolError> {
        let line = self.cur_line();
        match self.cur().clone() {
            Tok::IntLit(v) => {
                self.advance();
                Ok(Expr::new(ExprKind::IntLit(v), line))
            }
            Tok::StrLit(s) => {
                self.advance();
                Ok(Expr::new(ExprKind::StrLit(s), line))
            }
            Tok::BoolLit(b) => {
                self.advance();
                Ok(Expr::new(ExprKind::BoolLit(b), line))
            }
            Tok::ObjectId(name) => {
                self.advance();
                if name == "self" {
                    return Ok(Expr::new(ExprKind::SelfId, line));
                }
                if *self.cur() == Tok::LParen {
                    // Self-dispatch: id(args)
                    let args = self.parse_call_args()?;
                    return Ok(Expr::new(
                        ExprKind::Dispatch(None, name, args), line));
                }
                Ok(Expr::new(ExprKind::Id(name), line))
            }
            Tok::LParen => {
                self.advance();
                let e = self.parse_expr()?;
                self.expect(&Tok::RParen, "')'")?;
                Ok(e)
            }
            Tok::If => {
                self.advance();
                let cond = self.parse_expr()?;
                self.expect(&Tok::Then, "'then'")?;
                let then = self.parse_expr()?;
                self.expect(&Tok::Else, "'else'")?;
                let els = self.parse_expr()?;
                self.expect(&Tok::Fi, "'fi'")?;
                Ok(Expr::new(
                    ExprKind::If(Box::new(cond), Box::new(then), Box::new(els)),
                    line))
            }
            Tok::While => {
                self.advance();
                let cond = self.parse_expr()?;
                self.expect(&Tok::Loop, "'loop'")?;
                let body = self.parse_expr()?;
                self.expect(&Tok::Pool, "'pool'")?;
                Ok(Expr::new(ExprKind::While(Box::new(cond), Box::new(body)), line))
            }
            Tok::LBrace => {
                self.advance();
                let mut exprs = Vec::new();
                loop {
                    exprs.push(self.parse_expr()?);
                    self.expect(&Tok::Semi, "';' in block")?;
                    if *self.cur() == Tok::RBrace {
                        break;
                    }
                }
                self.expect(&Tok::RBrace, "'}'")?;
                Ok(Expr::new(ExprKind::Block(exprs), line))
            }
            Tok::Let => {
                self.advance();
                let mut bindings = Vec::new();
                loop {
                    let bline = self.cur_line();
                    let name = match self.advance() {
                        Tok::ObjectId(n) => n,
                        other => {
                            return Err(self.err(format!(
                                "syntax error: expected identifier in let, \
                                 found {:?}", other)))
                        }
                    };
                    self.expect(&Tok::Colon, "':' in let binding")?;
                    let ty = self.parse_type_name()?;
                    let init = if *self.cur() == Tok::Assign {
                        self.advance();
                        Some(self.parse_expr_no_comma()?)
                    } else {
                        None
                    };
                    bindings.push(LetBinding { name, ty, init, line: bline });
                    if *self.cur() == Tok::Comma {
                        self.advance();
                    } else {
                        break;
                    }
                }
                self.expect(&Tok::In, "'in'")?;
                let body = self.parse_expr()?;
                Ok(Expr::new(ExprKind::Let(bindings, Box::new(body)), line))
            }
            Tok::Case => {
                self.advance();
                let scrut = self.parse_expr()?;
                self.expect(&Tok::Of, "'of'")?;
                let mut branches = Vec::new();
                while *self.cur() != Tok::Esac {
                    let bline = self.cur_line();
                    let name = match self.advance() {
                        Tok::ObjectId(n) => n,
                        other => {
                            return Err(self.err(format!(
                                "syntax error: expected identifier in case \
                                 branch, found {:?}", other)))
                        }
                    };
                    self.expect(&Tok::Colon, "':' in case branch")?;
                    let ty = self.parse_type_name()?;
                    self.expect(&Tok::Arrow, "'=>' in case branch")?;
                    let body = self.parse_expr()?;
                    self.expect(&Tok::Semi, "';' after case branch")?;
                    branches.push(CaseBranch { name, ty, body, line: bline });
                }
                self.expect(&Tok::Esac, "'esac'")?;
                if branches.is_empty() {
                    return Err(self.err("syntax error: case with no branches"));
                }
                Ok(Expr::new(ExprKind::Case(Box::new(scrut), branches), line))
            }
            Tok::New => {
                self.advance();
                let ty = self.parse_type_name()?;
                Ok(Expr::new(ExprKind::New(ty), line))
            }
            other => Err(self.err(format!(
                "syntax error: unexpected token {:?}", other))),
        }
    }

    /// In a let binding, a comma separates bindings, so an initializer may not
    /// consume a top-level comma. COOL expressions never contain a bare comma
    /// outside call argument lists (which are parsed by parse_call_args), so a
    /// plain parse_expr is safe here; this alias documents that fact.
    fn parse_expr_no_comma(&mut self) -> Result<Expr, CoolError> {
        self.parse_expr()
    }
}
