//! Error type shared by every parser and coder.

use std::fmt;

/// Parse, decode and encode errors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// Input ends before a complete structure.
    Truncated {
        /// Structure being read.
        what: &'static str,
        /// Byte offset where the input ended.
        offset: usize,
    },
    /// A marker other than the one required at this position.
    BadMarker {
        /// Name of the required marker.
        expected: &'static str,
        /// Marker code found instead.
        found: u16,
        /// Byte offset of the found marker.
        offset: usize,
    },
    /// Values that break the standard or the file format.
    Invalid {
        /// Structure or parameter at fault.
        what: &'static str,
        /// What is wrong with it.
        detail: String,
    },
    /// Valid input outside what this implementation handles.
    Unsupported {
        /// Feature or structure concerned.
        what: &'static str,
        /// What is not handled.
        detail: String,
    },
    /// An allocation the memory limit or the system refused.
    Memory {
        /// Bytes asked for.
        bytes: u64,
    },
    /// A row source cannot start again from its first row.
    Rewind,
    /// Reading or writing a file failed.
    Io {
        /// The system's message.
        detail: String,
    },
}

impl Error {
    pub(crate) fn invalid(what: &'static str, detail: impl Into<String>) -> Self {
        Error::Invalid {
            what,
            detail: detail.into(),
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Truncated { what, offset } => write!(f, "{what} is cut short at byte {offset}"),
            Error::BadMarker {
                expected,
                found,
                offset,
            } => {
                write!(
                    f,
                    "expected {expected} at byte {offset}, found marker 0x{found:04X}"
                )
            }
            Error::Invalid { what, detail } => write!(f, "invalid {what}: {detail}"),
            Error::Unsupported { what, detail } => write!(f, "unsupported {what}: {detail}"),
            Error::Memory { bytes } => write!(f, "cannot allocate {bytes} bytes"),
            Error::Rewind => write!(f, "row source cannot rewind"),
            Error::Io { detail } => write!(f, "i/o: {detail}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io {
            detail: e.to_string(),
        }
    }
}

/// Result with [`Error`].
pub type Result<T> = std::result::Result<T, Error>;
