//! Lexer for COOL source.
//!
//! COOL lexical rules implemented here (per the COOL Reference Manual):
//! - Keywords are case-insensitive (`ClAsS` is legal), except that the
//!   boolean literals `true`/`false` must begin with a lowercase letter.
//! - `--` starts a line comment; `(* ... *)` are block comments and they nest.
//! - String literals support the standard escapes (\b \t \n \f \r \" \\),
//!   backslash-newline line continuation, and `\c` meaning `c` for any other
//!   character `c`.
//! - Type identifiers begin with an uppercase letter, object identifiers with
//!   a lowercase letter; `self` and `SELF_TYPE` are special.

use super::CoolError;

#[derive(Debug, Clone, PartialEq)]
pub enum Tok {
    // Keywords
    Class,
    Else,
    Fi,
    If,
    In,
    Inherits,
    IsVoid,
    Let,
    Loop,
    Pool,
    Then,
    While,
    Case,
    Esac,
    New,
    Of,
    Not,
    // Literals / identifiers
    BoolLit(bool),
    IntLit(i64),
    StrLit(String),
    TypeId(String),
    ObjectId(String),
    SelfType,
    // Symbols
    LParen,
    RParen,
    LBrace,
    RBrace,
    Semi,
    Colon,
    Comma,
    Dot,
    At,
    Tilde,
    Plus,
    Minus,
    Star,
    Slash,
    Lt,
    Le,
    Eq,
    Assign,     // <-
    Arrow,      // =>
    Eof,
}

#[derive(Debug, Clone)]
pub struct Token {
    pub tok: Tok,
    pub line: usize,
}

pub struct Lexer<'a> {
    src: &'a [u8],
    pos: usize,
    line: usize,
    file: &'a str,
}

impl<'a> Lexer<'a> {
    pub fn new(source: &'a str, file: &'a str) -> Self {
        Lexer { src: source.as_bytes(), pos: 0, line: 1, file }
    }

    fn err(&self, line: usize, msg: impl Into<String>) -> CoolError {
        CoolError::new(self.file, line, msg)
    }

    fn peek(&self) -> Option<u8> {
        self.src.get(self.pos).copied()
    }

    fn peek2(&self) -> Option<u8> {
        self.src.get(self.pos + 1).copied()
    }

    fn bump(&mut self) -> Option<u8> {
        let c = self.peek()?;
        self.pos += 1;
        if c == b'\n' {
            self.line += 1;
        }
        Some(c)
    }

    /// Skip whitespace and comments. Returns Err on unterminated block
    /// comments or a stray `*)`.
    fn skip_trivia(&mut self) -> Result<(), CoolError> {
        loop {
            match self.peek() {
                Some(c) if c.is_ascii_whitespace() => {
                    self.bump();
                }
                Some(b'-') if self.peek2() == Some(b'-') => {
                    // Line comment: consume to end of line.
                    while let Some(c) = self.peek() {
                        if c == b'\n' {
                            break;
                        }
                        self.bump();
                    }
                }
                Some(b'(') if self.peek2() == Some(b'*') => {
                    let start_line = self.line;
                    self.bump();
                    self.bump();
                    let mut depth = 1usize;
                    while depth > 0 {
                        match self.peek() {
                            None => {
                                return Err(self.err(
                                    start_line,
                                    "EOF in comment",
                                ))
                            }
                            Some(b'(') if self.peek2() == Some(b'*') => {
                                self.bump();
                                self.bump();
                                depth += 1;
                            }
                            Some(b'*') if self.peek2() == Some(b')') => {
                                self.bump();
                                self.bump();
                                depth -= 1;
                            }
                            _ => {
                                self.bump();
                            }
                        }
                    }
                }
                Some(b'*') if self.peek2() == Some(b')') => {
                    return Err(self.err(self.line, "Unmatched *)"));
                }
                _ => return Ok(()),
            }
        }
    }

    fn lex_string(&mut self, start_line: usize) -> Result<Token, CoolError> {
        // Opening quote already peeked, not consumed.
        self.bump(); // consume "
        let mut out: Vec<u8> = Vec::new();
        loop {
            match self.peek() {
                None => return Err(self.err(start_line, "EOF in string constant")),
                Some(b'"') => {
                    self.bump();
                    break;
                }
                Some(b'\n') => {
                    return Err(self.err(
                        start_line,
                        "Unterminated string constant",
                    ));
                }
                Some(0) => {
                    return Err(self.err(
                        start_line,
                        "String contains null character",
                    ));
                }
                Some(b'\\') => {
                    self.bump();
                    match self.peek() {
                        None => {
                            return Err(self.err(start_line, "EOF in string constant"))
                        }
                        Some(c) => {
                            self.bump();
                            match c {
                                b'b' => out.push(8),
                                b't' => out.push(b'\t'),
                                b'n' => out.push(b'\n'),
                                b'f' => out.push(12),
                                b'r' => out.push(b'\r'),
                                b'\n' => { /* line continuation: emits nothing */ }
                                0 => {
                                    return Err(self.err(
                                        start_line,
                                        "String contains escaped null character",
                                    ))
                                }
                                other => out.push(other),
                            }
                        }
                    }
                }
                Some(c) => {
                    self.bump();
                    out.push(c);
                }
            }
        }
        if out.len() > 1024 {
            return Err(self.err(start_line, "String constant too long"));
        }
        let s = String::from_utf8_lossy(&out).into_owned();
        Ok(Token { tok: Tok::StrLit(s), line: start_line })
    }

    fn lex_word(&mut self, start_line: usize) -> Token {
        let start = self.pos;
        while let Some(c) = self.peek() {
            if c.is_ascii_alphanumeric() || c == b'_' {
                self.bump();
            } else {
                break;
            }
        }
        let word = std::str::from_utf8(&self.src[start..self.pos])
            .unwrap_or("")
            .to_string();
        let lower = word.to_ascii_lowercase();
        // true/false must start with a lowercase letter (spec).
        let tok = match lower.as_str() {
            "class" => Tok::Class,
            "else" => Tok::Else,
            "fi" => Tok::Fi,
            "if" => Tok::If,
            "in" => Tok::In,
            "inherits" => Tok::Inherits,
            "isvoid" => Tok::IsVoid,
            "let" => Tok::Let,
            "loop" => Tok::Loop,
            "pool" => Tok::Pool,
            "then" => Tok::Then,
            "while" => Tok::While,
            "case" => Tok::Case,
            "esac" => Tok::Esac,
            "new" => Tok::New,
            "of" => Tok::Of,
            "not" => Tok::Not,
            "self_type" => Tok::SelfType,
            "true" if word.as_bytes()[0] == b't' => Tok::BoolLit(true),
            "false" if word.as_bytes()[0] == b'f' => Tok::BoolLit(false),
            _ => {
                if word.as_bytes()[0].is_ascii_uppercase() {
                    Tok::TypeId(word)
                } else {
                    Tok::ObjectId(word)
                }
            }
        };
        Token { tok, line: start_line }
    }

    pub fn tokenize(mut self) -> Result<Vec<Token>, CoolError> {
        let mut tokens = Vec::new();
        loop {
            self.skip_trivia()?;
            let line = self.line;
            let c = match self.peek() {
                None => {
                    tokens.push(Token { tok: Tok::Eof, line });
                    break;
                }
                Some(c) => c,
            };
            let tok = match c {
                b'"' => {
                    tokens.push(self.lex_string(line)?);
                    continue;
                }
                b'0'..=b'9' => {
                    let start = self.pos;
                    while matches!(self.peek(), Some(d) if d.is_ascii_digit()) {
                        self.bump();
                    }
                    let text = std::str::from_utf8(&self.src[start..self.pos])
                        .unwrap_or("0")
                        .to_string();
                    let val: i64 = text.parse().unwrap_or(i64::MAX);
                    Tok::IntLit(val)
                }
                _ if c.is_ascii_alphabetic() || c == b'_' => {
                    tokens.push(self.lex_word(line));
                    continue;
                }
                b'(' => { self.bump(); Tok::LParen }
                b')' => { self.bump(); Tok::RParen }
                b'{' => { self.bump(); Tok::LBrace }
                b'}' => { self.bump(); Tok::RBrace }
                b';' => { self.bump(); Tok::Semi }
                b':' => { self.bump(); Tok::Colon }
                b',' => { self.bump(); Tok::Comma }
                b'.' => { self.bump(); Tok::Dot }
                b'@' => { self.bump(); Tok::At }
                b'~' => { self.bump(); Tok::Tilde }
                b'+' => { self.bump(); Tok::Plus }
                b'-' => { self.bump(); Tok::Minus }
                b'*' => { self.bump(); Tok::Star }
                b'/' => { self.bump(); Tok::Slash }
                b'=' => {
                    if self.peek2() == Some(b'>') {
                        self.bump();
                        self.bump();
                        Tok::Arrow
                    } else {
                        self.bump();
                        Tok::Eq
                    }
                }
                b'<' => {
                    match self.peek2() {
                        Some(b'=') => {
                            self.bump();
                            self.bump();
                            Tok::Le
                        }
                        Some(b'-') => {
                            self.bump();
                            self.bump();
                            Tok::Assign
                        }
                        _ => {
                            self.bump();
                            Tok::Lt
                        }
                    }
                }
                _ => {
                    return Err(self.err(
                        line,
                        format!("lexical error: unexpected character '{}'",
                                (c as char).escape_default()),
                    ));
                }
            };
            tokens.push(Token { tok, line });
        }
        Ok(tokens)
    }
}
