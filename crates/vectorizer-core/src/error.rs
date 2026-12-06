#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("image decode/encode error: {0}")]
    Image(String),
    #[error("preset parse error at line {line}: {msg}")]
    PresetParse { line: usize, msg: String },
    #[error("invalid parameter: {0}")]
    InvalidParameter(String),
    #[error("stage {stage:?} failed: {msg}")]
    Stage { stage: crate::progress::Stage, msg: String },
    #[error("cancelled")]
    Cancelled,
    #[error("not ready: {0}")]
    NotReady(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

pub type Result<T> = std::result::Result<T, Error>;
