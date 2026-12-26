use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    Truncated {
        what: &'static str,
        offset: usize,
    },
    BadMarker {
        expected: &'static str,
        found: u16,
        offset: usize,
    },
    Invalid {
        what: &'static str,
        detail: String,
    },
    Unsupported {
        what: &'static str,
        detail: String,
    },
    Memory {
        bytes: u64,
    },
    Rewind,
    Io {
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

pub type Result<T> = std::result::Result<T, Error>;
