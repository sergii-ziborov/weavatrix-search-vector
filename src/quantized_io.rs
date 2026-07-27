use crate::quantized::{QuantizationKind, QuantizedIndex, QuantizedStorage};
use crate::{DistanceMetric, IndexConfig, SearchError};
use std::io::{Read, Write};
use std::path::Path;

const MAGIC: &[u8; 8] = b"WVQNT003";
const VERSION: u32 = 1;
const HEADER_LEN: usize = 128;
const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

impl QuantizedIndex {
    /// Serializes the complete compact index into a checksummed buffer.
    ///
    /// # Errors
    ///
    /// Returns a capacity or allocation error.
    pub fn to_bytes(&self) -> Result<Vec<u8>, SearchError> {
        encode(self)
    }

    /// Restores and fully validates a compact index from a buffer.
    ///
    /// # Errors
    ///
    /// Returns a typed format, integrity, configuration, or allocation error.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, SearchError> {
        decode(bytes)
    }

    /// Writes the checksummed compact representation to a stream.
    ///
    /// # Errors
    ///
    /// Returns a serialization or stream error.
    pub fn write_to(&self, mut writer: impl Write) -> Result<(), SearchError> {
        writer
            .write_all(&self.to_bytes()?)
            .map_err(|error| SearchError::storage("write quantized snapshot", &error))
    }

    /// Reads and validates a compact representation from a stream.
    ///
    /// # Errors
    ///
    /// Returns a stream, format, integrity, or allocation error.
    pub fn read_from(mut reader: impl Read) -> Result<Self, SearchError> {
        let mut bytes = Vec::new();
        reader
            .read_to_end(&mut bytes)
            .map_err(|error| SearchError::storage("read quantized snapshot", &error))?;
        Self::from_bytes(&bytes)
    }

    /// Atomically saves a checksummed compact snapshot.
    ///
    /// # Errors
    ///
    /// Returns a serialization or filesystem error.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), SearchError> {
        crate::bundle::atomic_write(path.as_ref(), &self.to_bytes()?)
    }

    /// Loads and validates a compact snapshot.
    ///
    /// # Errors
    ///
    /// Returns a filesystem, format, integrity, or allocation error.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, SearchError> {
        let bytes = std::fs::read(path.as_ref())
            .map_err(|error| SearchError::storage("read quantized snapshot", &error))?;
        Self::from_bytes(&bytes)
    }
}

pub(crate) fn encode(index: &QuantizedIndex) -> Result<Vec<u8>, SearchError> {
    let storage_len = index.storage.len();
    let payload_len = index
        .keys
        .len()
        .checked_mul(8)
        .and_then(|value| value.checked_add(index.squared_norms.len().checked_mul(4)?))
        .and_then(|value| value.checked_add(index.storage.byte_len()?))
        .ok_or(SearchError::CapacityOverflow)?;
    let file_len = HEADER_LEN
        .checked_add(payload_len)
        .ok_or(SearchError::CapacityOverflow)?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(file_len)
        .map_err(|_| SearchError::AllocationFailed)?;
    bytes.extend_from_slice(MAGIC);
    bytes.resize(HEADER_LEN, 0);
    for key in &index.keys {
        bytes.extend_from_slice(&key.to_le_bytes());
    }
    for norm in &index.squared_norms {
        bytes.extend_from_slice(&norm.to_bits().to_le_bytes());
    }
    index.storage.encode_into(&mut bytes);
    let payload_checksum = checksum(&bytes[HEADER_LEN..]);
    put_u32(&mut bytes, 8, VERSION);
    put_u32(
        &mut bytes,
        12,
        u32::try_from(HEADER_LEN).expect("fixed header length fits u32"),
    );
    put_u64(&mut bytes, 16, payload_checksum);
    put_u64(&mut bytes, 24, to_u64(file_len)?);
    put_u64(&mut bytes, 32, to_u64(index.config.dimensions)?);
    put_u64(&mut bytes, 40, to_u64(index.keys.len())?);
    put_u32(&mut bytes, 48, metric_code(index.config.metric));
    put_u32(&mut bytes, 52, kind_code(index.kind));
    put_u64(&mut bytes, 56, to_u64(index.config.connectivity)?);
    put_u64(&mut bytes, 64, to_u64(index.config.expansion_build)?);
    put_u64(&mut bytes, 72, to_u64(index.config.expansion_query)?);
    put_u64(&mut bytes, 80, to_u64(index.config.replicas)?);
    put_u64(&mut bytes, 88, to_u64(index.config.build_threads)?);
    put_u64(&mut bytes, 96, to_u64(index.config.query_threads)?);
    put_u64(&mut bytes, 104, index.config.seed);
    put_u64(&mut bytes, 112, to_u64(index.words_per_vector)?);
    put_u64(&mut bytes, 120, to_u64(storage_len)?);
    Ok(bytes)
}

#[allow(clippy::too_many_lines)]
pub(crate) fn decode(bytes: &[u8]) -> Result<QuantizedIndex, SearchError> {
    if bytes.len() < HEADER_LEN || bytes.get(..8) != Some(MAGIC.as_slice()) {
        return Err(SearchError::CorruptSnapshot(
            "quantized snapshot header is invalid",
        ));
    }
    let version = read_u32(bytes, 8)?;
    if version != VERSION {
        return Err(SearchError::UnsupportedSnapshotVersion(version));
    }
    if read_u32(bytes, 12)? as usize != HEADER_LEN {
        return Err(SearchError::CorruptSnapshot(
            "quantized snapshot header length does not match",
        ));
    }
    if to_usize(read_u64(bytes, 24)?)? != bytes.len() {
        return Err(SearchError::CorruptSnapshot(
            "quantized snapshot file length does not match",
        ));
    }
    if checksum(&bytes[HEADER_LEN..]) != read_u64(bytes, 16)? {
        return Err(SearchError::CorruptSnapshot(
            "quantized snapshot checksum does not match",
        ));
    }
    let dimensions = to_usize(read_u64(bytes, 32)?)?;
    let count = to_usize(read_u64(bytes, 40)?)?;
    let metric = decode_metric(read_u32(bytes, 48)?)?;
    let kind = decode_kind(read_u32(bytes, 52)?)?;
    let config = IndexConfig {
        dimensions,
        metric,
        connectivity: to_usize(read_u64(bytes, 56)?)?,
        expansion_build: to_usize(read_u64(bytes, 64)?)?,
        expansion_query: to_usize(read_u64(bytes, 72)?)?,
        replicas: to_usize(read_u64(bytes, 80)?)?,
        build_threads: to_usize(read_u64(bytes, 88)?)?,
        query_threads: to_usize(read_u64(bytes, 96)?)?,
        seed: read_u64(bytes, 104)?,
    };
    config.validate()?;
    if matches!(kind, QuantizationKind::Int8 | QuantizationKind::Binary)
        && metric != DistanceMetric::Cosine
    {
        return Err(SearchError::CorruptSnapshot(
            "quantized snapshot kind and metric are incompatible",
        ));
    }
    let words_per_vector = to_usize(read_u64(bytes, 112)?)?;
    let storage_len = to_usize(read_u64(bytes, 120)?)?;
    let expected_words = dimensions.div_ceil(64);
    if words_per_vector != expected_words {
        return Err(SearchError::CorruptSnapshot(
            "quantized snapshot binary stride does not match dimensions",
        ));
    }
    let expected_storage = if kind == QuantizationKind::Binary {
        count
            .checked_mul(words_per_vector)
            .ok_or(SearchError::CapacityOverflow)?
    } else {
        count
            .checked_mul(dimensions)
            .ok_or(SearchError::CapacityOverflow)?
    };
    if storage_len != expected_storage {
        return Err(SearchError::CorruptSnapshot(
            "quantized snapshot storage length does not match",
        ));
    }
    let mut cursor = HEADER_LEN;
    let keys = decode_u64s(bytes, &mut cursor, count)?;
    if keys.windows(2).any(|pair| pair[0] >= pair[1]) {
        return Err(SearchError::CorruptSnapshot(
            "quantized snapshot keys are not strictly ordered",
        ));
    }
    let squared_norms = decode_f32s(bytes, &mut cursor, count)?;
    if squared_norms.iter().any(|norm| {
        !norm.is_finite() || *norm < 0.0 || (metric == DistanceMetric::Cosine && *norm == 0.0)
    }) {
        return Err(SearchError::CorruptSnapshot(
            "quantized snapshot norms are invalid",
        ));
    }
    let storage = QuantizedStorage::decode(kind, bytes, &mut cursor, storage_len)?;
    if cursor != bytes.len() {
        return Err(SearchError::CorruptSnapshot(
            "quantized snapshot contains trailing bytes",
        ));
    }
    Ok(QuantizedIndex {
        config,
        kind,
        keys,
        storage,
        squared_norms,
        words_per_vector,
    })
}

impl QuantizedStorage {
    fn byte_len(&self) -> Option<usize> {
        match self {
            Self::BFloat16(values) | Self::Float16(values) => values.len().checked_mul(2),
            Self::Float8E4M3(values) => Some(values.len()),
            Self::Int8(values) => Some(values.len()),
            Self::Binary(values) => values.len().checked_mul(8),
        }
    }

    fn encode_into(&self, bytes: &mut Vec<u8>) {
        match self {
            Self::BFloat16(values) | Self::Float16(values) => {
                for value in values {
                    bytes.extend_from_slice(&value.to_le_bytes());
                }
            }
            Self::Float8E4M3(values) => bytes.extend_from_slice(values),
            Self::Int8(values) => bytes.extend(values.iter().map(|value| value.to_le_bytes()[0])),
            Self::Binary(values) => {
                for value in values {
                    bytes.extend_from_slice(&value.to_le_bytes());
                }
            }
        }
    }

    fn decode(
        kind: QuantizationKind,
        bytes: &[u8],
        cursor: &mut usize,
        length: usize,
    ) -> Result<Self, SearchError> {
        Ok(match kind {
            QuantizationKind::BFloat16 | QuantizationKind::Float16 => {
                let values = decode_u16s(bytes, cursor, length)?;
                if kind == QuantizationKind::BFloat16 {
                    Self::BFloat16(values)
                } else {
                    Self::Float16(values)
                }
            }
            QuantizationKind::Float8E4M3 => Self::Float8E4M3(take(bytes, cursor, length)?.to_vec()),
            QuantizationKind::Int8 => Self::Int8(
                take(bytes, cursor, length)?
                    .iter()
                    .map(|value| i8::from_le_bytes([*value]))
                    .collect(),
            ),
            QuantizationKind::Binary => Self::Binary(decode_u64s(bytes, cursor, length)?),
        })
    }
}

fn decode_u16s(bytes: &[u8], cursor: &mut usize, length: usize) -> Result<Vec<u16>, SearchError> {
    let raw = take(
        bytes,
        cursor,
        length.checked_mul(2).ok_or(SearchError::CapacityOverflow)?,
    )?;
    Ok(raw
        .chunks_exact(2)
        .map(|chunk| u16::from_le_bytes(chunk.try_into().expect("two-byte chunk")))
        .collect())
}

fn decode_u64s(bytes: &[u8], cursor: &mut usize, length: usize) -> Result<Vec<u64>, SearchError> {
    let raw = take(
        bytes,
        cursor,
        length.checked_mul(8).ok_or(SearchError::CapacityOverflow)?,
    )?;
    Ok(raw
        .chunks_exact(8)
        .map(|chunk| u64::from_le_bytes(chunk.try_into().expect("eight-byte chunk")))
        .collect())
}

fn decode_f32s(bytes: &[u8], cursor: &mut usize, length: usize) -> Result<Vec<f32>, SearchError> {
    let raw = take(
        bytes,
        cursor,
        length.checked_mul(4).ok_or(SearchError::CapacityOverflow)?,
    )?;
    Ok(raw
        .chunks_exact(4)
        .map(|chunk| {
            f32::from_bits(u32::from_le_bytes(
                chunk.try_into().expect("four-byte chunk"),
            ))
        })
        .collect())
}

fn take<'a>(bytes: &'a [u8], cursor: &mut usize, length: usize) -> Result<&'a [u8], SearchError> {
    let end = cursor
        .checked_add(length)
        .ok_or(SearchError::CapacityOverflow)?;
    let value = bytes.get(*cursor..end).ok_or(SearchError::CorruptSnapshot(
        "quantized snapshot payload is truncated",
    ))?;
    *cursor = end;
    Ok(value)
}

const fn metric_code(metric: DistanceMetric) -> u32 {
    match metric {
        DistanceMetric::Cosine => 0,
        DistanceMetric::Dot => 1,
        DistanceMetric::SquaredEuclidean => 2,
    }
}

fn decode_metric(code: u32) -> Result<DistanceMetric, SearchError> {
    match code {
        0 => Ok(DistanceMetric::Cosine),
        1 => Ok(DistanceMetric::Dot),
        2 => Ok(DistanceMetric::SquaredEuclidean),
        _ => Err(SearchError::CorruptSnapshot(
            "quantized snapshot metric is unknown",
        )),
    }
}

const fn kind_code(kind: QuantizationKind) -> u32 {
    match kind {
        QuantizationKind::BFloat16 => 0,
        QuantizationKind::Float16 => 1,
        QuantizationKind::Float8E4M3 => 2,
        QuantizationKind::Int8 => 3,
        QuantizationKind::Binary => 4,
    }
}

fn decode_kind(code: u32) -> Result<QuantizationKind, SearchError> {
    match code {
        0 => Ok(QuantizationKind::BFloat16),
        1 => Ok(QuantizationKind::Float16),
        2 => Ok(QuantizationKind::Float8E4M3),
        3 => Ok(QuantizationKind::Int8),
        4 => Ok(QuantizationKind::Binary),
        _ => Err(SearchError::CorruptSnapshot(
            "quantized snapshot kind is unknown",
        )),
    }
}

fn checksum(bytes: &[u8]) -> u64 {
    bytes.iter().fold(FNV_OFFSET, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(FNV_PRIME)
    })
}

fn read_u32(bytes: &[u8], offset: usize) -> Result<u32, SearchError> {
    Ok(u32::from_le_bytes(
        bytes
            .get(offset..offset + 4)
            .ok_or(SearchError::CorruptSnapshot(
                "quantized snapshot header is truncated",
            ))?
            .try_into()
            .expect("checked four-byte header value"),
    ))
}

fn read_u64(bytes: &[u8], offset: usize) -> Result<u64, SearchError> {
    Ok(u64::from_le_bytes(
        bytes
            .get(offset..offset + 8)
            .ok_or(SearchError::CorruptSnapshot(
                "quantized snapshot header is truncated",
            ))?
            .try_into()
            .expect("checked eight-byte header value"),
    ))
}

fn put_u32(bytes: &mut [u8], offset: usize, value: u32) {
    bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

fn put_u64(bytes: &mut [u8], offset: usize, value: u64) {
    bytes[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
}

fn to_u64(value: usize) -> Result<u64, SearchError> {
    u64::try_from(value).map_err(|_| SearchError::CapacityOverflow)
}

fn to_usize(value: u64) -> Result<usize, SearchError> {
    usize::try_from(value).map_err(|_| SearchError::CapacityOverflow)
}
