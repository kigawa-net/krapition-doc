//! Framed TCP transport: `[u32 len][Header 64B][payload]`.
//!
//! Streams are type-erased to [`BoxStream`] so plaintext TCP and TLS
//! share one framing implementation.

use krapition_protocol::{CodecError, Message, decode_frame, encode_frame, max_frame_bytes};
use std::io;
use tokio::io::{AsyncRead, AsyncWrite, AsyncReadExt, AsyncWriteExt};

/// Any bidirectional byte stream (plaintext TCP or TLS).
pub trait IoStream: AsyncRead + AsyncWrite {}
impl<T: AsyncRead + AsyncWrite> IoStream for T {}
pub type BoxStream = Box<dyn IoStream + Unpin + Send>;

pub fn boxed<S>(s: S) -> BoxStream
where
    S: AsyncRead + AsyncWrite + Unpin + Send + 'static,
{
    Box::new(s)
}

#[derive(Debug)]
pub enum TransportError {
    Io(io::Error),
    Codec(CodecError),
}

impl std::fmt::Display for TransportError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TransportError::Io(e) => write!(f, "io: {e}"),
            TransportError::Codec(e) => write!(f, "codec: {e}"),
        }
    }
}

impl std::error::Error for TransportError {}

impl From<io::Error> for TransportError {
    fn from(e: io::Error) -> Self {
        TransportError::Io(e)
    }
}

impl From<CodecError> for TransportError {
    fn from(e: CodecError) -> Self {
        TransportError::Codec(e)
    }
}

fn frame_error(msg: &str) -> TransportError {
    TransportError::Io(io::Error::new(io::ErrorKind::InvalidData, msg))
}

/// Read one length-prefixed frame and decode it.
pub async fn read_message<S>(stream: &mut S) -> Result<Message, TransportError>
where
    S: AsyncReadExt + Unpin,
{
    let len = stream.read_u32().await? as usize;
    if len < krapition_protocol::HEADER_LEN || len > max_frame_bytes() {
        return Err(frame_error("bad frame length"));
    }
    let mut buf = vec![0u8; len];
    stream.read_exact(&mut buf).await?;
    Ok(decode_frame(&buf)?)
}

/// Encode and write one message.
pub async fn write_message<S>(
    stream: &mut S,
    source: [u8; 32],
    epoch: u64,
    seq: u64,
    msg: &Message,
) -> Result<(), TransportError>
where
    S: AsyncWriteExt + Unpin,
{
    let frame = encode_frame(source, epoch, seq, msg)?;
    stream.write_all(&frame).await?;
    Ok(())
}
