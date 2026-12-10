//! COOL (Classroom Object-Oriented Language) frontend.
//!
//! COOL is the teaching language from Stanford's CS143 compiler course.
//! This frontend lexes, parses, and type-checks COOL source, then transpiles
//! it to C99 source which is handed to CCC's normal C pipeline. See COOL.md
//! at the repository root for the supported language subset, the object
//! representation, and the limitations. Memory is plain malloc by default;
//! `--cool-gc` switches the generated code to a conservative mark-and-sweep
//! collector in the runtime.
//!
//! Pipeline: lexer -> parser (AST) -> checker (semantic analysis and the
//! class/feature tables shared with code generation) -> codegen (C99 text).

pub mod ast;
pub mod checker;
pub mod codegen;
pub mod lexer;
pub mod parser;

/// A COOL compile error with source location, formatted in the same
/// `file:line: error: message` style the C frontend's diagnostics use.
#[derive(Debug, Clone)]
pub struct CoolError {
    pub message: String,
}

impl CoolError {
    pub fn new(file: &str, line: usize, msg: impl Into<String>) -> Self {
        CoolError {
            message: format!("{}:{}: error: {}", file, line, msg.into()),
        }
    }
}

impl std::fmt::Display for CoolError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.message)
    }
}

/// Compile COOL source text to C99 source text.
///
/// `filename` is used only for error messages. On failure returns the first
/// error encountered, already formatted with its location. When `gc` is
/// true the generated C defines COOL_GC, routing runtime allocations
/// through the conservative garbage collector (see runtime/gc.c).
pub fn compile_cool_to_c(source: &str, filename: &str, gc: bool) -> Result<String, String> {
    let tokens = lexer::Lexer::new(source, filename)
        .tokenize()
        .map_err(|e| e.message)?;
    let mut parser = parser::Parser::new(tokens, filename);
    let program = parser.parse_program().map_err(|e| e.message)?;
    let info = checker::check_program(&program, filename).map_err(|e| e.message)?;
    Ok(codegen::generate(&program, &info, gc))
}
