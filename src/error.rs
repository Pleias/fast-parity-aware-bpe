//! Errors of the trainer and the text pipeline.

use std::fmt;
use std::path::PathBuf;

/// What went wrong. Input errors name the file (and the line, when there is one).
#[derive(Debug)]
pub enum Error {
    /// A file could not be read or written.
    Io { path: PathBuf, source: std::io::Error },
    /// A line of an input file is not in the expected format.
    Parse { file: String, line: usize, message: String },
    /// The input or the options do not fit together.
    Input(String),
    /// A check inside the trainer failed. This is a bug: please report it with the input that caused it.
    Internal(String),
}

/// Result with [`Error`].
pub type Result<T> = std::result::Result<T, Error>;

impl Error {
    pub(crate) fn io(path: impl Into<PathBuf>, source: std::io::Error) -> Self {
        Error::Io { path: path.into(), source }
    }
    pub(crate) fn input(message: impl Into<String>) -> Self {
        Error::Input(message.into())
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io { path, source } => write!(f, "{}: {source}", path.display()),
            Error::Parse { file, line, message } => write!(f, "{file}:{line}: {message}"),
            Error::Input(m) => write!(f, "{m}"),
            Error::Internal(m) => write!(f, "internal error (please report it): {m}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Io { source, .. } => Some(source),
            _ => None,
        }
    }
}
