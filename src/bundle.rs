use crate::metadata::{Metadata, MetadataIndex, MetadataValue};
use crate::mutable::{MutableSnapshot, MutableVectorIndex};
use crate::quantized::QuantizedIndex;
use crate::vector::squared_norm;
use crate::{DistanceMetric, SearchError, VectorIndex};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::OpenOptions;
use std::io::Write;
use std::path::Path;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

const MAGIC: &[u8; 8] = b"WVSBND03";
const VERSION: u32 = 2;
const HEADER_LEN: usize = 80;
const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/// Atomic persistence unit for mutable f32 state and an optional compact
/// representation.
#[derive(Debug)]
pub struct IndexBundle {
    mutable: MutableVectorIndex,
    quantized: Option<QuantizedIndex>,
}

impl IndexBundle {
    /// Creates a validated bundle.
    ///
    /// # Errors
    ///
    /// Returns an error when the compact representation does not describe the
    /// same active key set and configuration as the mutable index.
    pub fn new(
        mutable: MutableVectorIndex,
        quantized: Option<QuantizedIndex>,
    ) -> Result<Self, SearchError> {
        validate_quantized(&mutable.snapshot(), quantized.as_ref())?;
        Ok(Self { mutable, quantized })
    }

    /// Returns the mutable f32 index and its delta/metadata state.
    #[must_use]
    pub const fn mutable(&self) -> &MutableVectorIndex {
        &self.mutable
    }

    /// Returns mutable access to the f32 index.
    ///
    /// Callers replacing active vectors must also replace or remove the
    /// compact representation before saving.
    #[must_use]
    pub const fn mutable_mut(&mut self) -> &mut MutableVectorIndex {
        &mut self.mutable
    }

    /// Returns the optional compact representation.
    #[must_use]
    pub const fn quantized(&self) -> Option<&QuantizedIndex> {
        self.quantized.as_ref()
    }

    /// Replaces the compact representation after validating bundle identity.
    ///
    /// # Errors
    ///
    /// Returns an error when config or active keys differ.
    pub fn set_quantized(&mut self, quantized: Option<QuantizedIndex>) -> Result<(), SearchError> {
        validate_quantized(&self.mutable.snapshot(), quantized.as_ref())?;
        self.quantized = quantized;
        Ok(())
    }

    /// Consumes the bundle.
    #[must_use]
    pub fn into_parts(self) -> (MutableVectorIndex, Option<QuantizedIndex>) {
        (self.mutable, self.quantized)
    }

    /// Atomically saves vectors, graphs, mutation delta, metadata, and compact
    /// representation under one checksum.
    ///
    /// # Errors
    ///
    /// Returns a consistency, serialization, or filesystem error.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), SearchError> {
        save_complete(&self.mutable, self.quantized.as_ref(), path.as_ref())
    }

    /// Loads and validates a complete bundle.
    ///
    /// # Errors
    ///
    /// Returns a filesystem, integrity, format, or consistency error.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, SearchError> {
        let (mutable, quantized) = load_complete(path.as_ref())?;
        Self::new(mutable, quantized)
    }
}

pub(crate) fn save_mutable(index: &MutableVectorIndex, target: &Path) -> Result<(), SearchError> {
    save_complete(index, None, target)
}

fn save_complete(
    index: &MutableVectorIndex,
    quantized: Option<&QuantizedIndex>,
    target: &Path,
) -> Result<(), SearchError> {
    let snapshot = index.snapshot();
    validate_quantized(&snapshot, quantized)?;
    let base = snapshot_bytes(&snapshot.base, "base")?;
    let sealed = snapshot
        .sealed
        .as_deref()
        .map(|index| snapshot_bytes(index, "sealed"))
        .transpose()?
        .unwrap_or_default();
    let quantized = quantized
        .map(crate::quantized_io::encode)
        .transpose()?
        .unwrap_or_default();
    let mut encoder = Encoder::with_header()?;
    encoder.bytes(&base)?;
    encoder.bytes(&sealed)?;
    for (key, vector) in &snapshot.pending {
        encoder.u64(*key)?;
        encoder.f32s(vector)?;
    }
    for key in &snapshot.deleted {
        encoder.u64(*key)?;
    }
    for (key, metadata) in snapshot.metadata.iter() {
        encoder.u64(key)?;
        encoder.u32(to_u32(metadata.len())?)?;
        for (field, value) in metadata.iter() {
            encoder.length_prefixed(field.as_bytes())?;
            encode_value(&mut encoder, value)?;
        }
    }
    encoder.bytes(&quantized)?;
    let file_len = encoder.data.len();
    let checksum = checksum(&encoder.data[HEADER_LEN..]);
    put_u32(&mut encoder.data, 8, VERSION);
    put_u32(
        &mut encoder.data,
        12,
        u32::try_from(HEADER_LEN).expect("fixed bundle header length fits u32"),
    );
    put_u64(&mut encoder.data, 16, checksum);
    put_u64(&mut encoder.data, 24, to_u64(file_len)?);
    put_u64(&mut encoder.data, 32, to_u64(base.len())?);
    put_u64(&mut encoder.data, 40, to_u64(sealed.len())?);
    put_u64(&mut encoder.data, 48, to_u64(snapshot.pending.len())?);
    put_u64(&mut encoder.data, 56, to_u64(snapshot.deleted.len())?);
    put_u64(&mut encoder.data, 64, to_u64(snapshot.metadata.len())?);
    put_u64(&mut encoder.data, 72, to_u64(quantized.len())?);
    atomic_write(target, &encoder.data)
}

#[allow(clippy::too_many_lines)]
pub(crate) fn load_mutable(path: &Path) -> Result<MutableVectorIndex, SearchError> {
    load_complete(path).map(|(mutable, _)| mutable)
}

#[allow(clippy::too_many_lines)]
fn load_complete(path: &Path) -> Result<(MutableVectorIndex, Option<QuantizedIndex>), SearchError> {
    let bytes = std::fs::read(path).map_err(|error| SearchError::storage("read bundle", &error))?;
    if bytes.get(..8) != Some(MAGIC.as_slice()) {
        return Ok((
            MutableVectorIndex::from_index(VectorIndex::load(path)?),
            None,
        ));
    }
    if bytes.len() < HEADER_LEN {
        return Err(SearchError::CorruptSnapshot("bundle header is truncated"));
    }
    let version = read_u32(&bytes, 8)?;
    if version != 1 && version != VERSION {
        return Err(SearchError::UnsupportedSnapshotVersion(version));
    }
    if read_u32(&bytes, 12)? as usize != HEADER_LEN {
        return Err(SearchError::CorruptSnapshot(
            "bundle header length does not match",
        ));
    }
    if to_usize(read_u64(&bytes, 24)?)? != bytes.len() {
        return Err(SearchError::CorruptSnapshot(
            "bundle file length does not match",
        ));
    }
    if checksum(&bytes[HEADER_LEN..]) != read_u64(&bytes, 16)? {
        return Err(SearchError::CorruptSnapshot(
            "bundle payload checksum does not match",
        ));
    }
    let base_len = to_usize(read_u64(&bytes, 32)?)?;
    let sealed_len = to_usize(read_u64(&bytes, 40)?)?;
    let pending_count = to_usize(read_u64(&bytes, 48)?)?;
    let deleted_count = to_usize(read_u64(&bytes, 56)?)?;
    let metadata_count = to_usize(read_u64(&bytes, 64)?)?;
    let quantized_len = if version >= 2 {
        to_usize(read_u64(&bytes, 72)?)?
    } else {
        0
    };
    let mut decoder = Decoder::new(&bytes, HEADER_LEN);
    let base = Arc::new(load_snapshot_bytes(decoder.take(base_len)?, "base")?);
    let sealed = if sealed_len == 0 {
        None
    } else {
        Some(Arc::new(load_snapshot_bytes(
            decoder.take(sealed_len)?,
            "sealed",
        )?))
    };
    if sealed
        .as_ref()
        .is_some_and(|index| index.config() != base.config())
    {
        return Err(SearchError::CorruptSnapshot(
            "sealed delta config differs from base",
        ));
    }
    let dimensions = base.dimensions();
    let mut pending = BTreeMap::new();
    for position in 0..pending_count {
        let key = decoder.u64()?;
        let vector = decoder.f32s(dimensions)?;
        validate_prepared(base.config().metric, &vector, position)?;
        if pending.insert(key, vector).is_some() {
            return Err(SearchError::CorruptSnapshot(
                "bundle pending keys are duplicated",
            ));
        }
    }
    let mut deleted = BTreeSet::new();
    for _ in 0..deleted_count {
        if !deleted.insert(decoder.u64()?) {
            return Err(SearchError::CorruptSnapshot(
                "bundle tombstones are duplicated",
            ));
        }
    }
    if pending.keys().any(|key| deleted.contains(key)) {
        return Err(SearchError::CorruptSnapshot(
            "bundle key is both pending and deleted",
        ));
    }
    let mut metadata = MetadataIndex::new();
    for _ in 0..metadata_count {
        let key = decoder.u64()?;
        let field_count = decoder.u32()? as usize;
        let mut record = Metadata::new();
        for _ in 0..field_count {
            let field = String::from_utf8(decoder.length_prefixed()?.to_vec())
                .map_err(|_| SearchError::CorruptSnapshot("metadata field is not UTF-8"))?;
            if record.insert(field, decode_value(&mut decoder)?).is_some() {
                return Err(SearchError::CorruptSnapshot("metadata field is duplicated"));
            }
        }
        if metadata.insert(key, record).is_some() {
            return Err(SearchError::CorruptSnapshot(
                "metadata record key is duplicated",
            ));
        }
    }
    let quantized = if quantized_len == 0 {
        None
    } else {
        Some(crate::quantized_io::decode(decoder.take(quantized_len)?)?)
    };
    if !decoder.is_finished() {
        return Err(SearchError::CorruptSnapshot(
            "bundle contains trailing payload bytes",
        ));
    }
    let mutable = MutableVectorIndex::from_snapshot(MutableSnapshot {
        config: base.config().clone(),
        base,
        sealed,
        pending,
        deleted,
        metadata,
    });
    validate_quantized(&mutable.snapshot(), quantized.as_ref())?;
    Ok((mutable, quantized))
}

fn validate_quantized(
    snapshot: &MutableSnapshot,
    quantized: Option<&QuantizedIndex>,
) -> Result<(), SearchError> {
    let Some(quantized) = quantized else {
        return Ok(());
    };
    if quantized.config() != &snapshot.config {
        return Err(SearchError::InvalidConfig(
            "bundle quantized config differs from mutable config",
        ));
    }
    let mut active = snapshot.base.keys().collect::<BTreeSet<_>>();
    if let Some(sealed) = &snapshot.sealed {
        active.extend(sealed.keys());
    }
    active.extend(snapshot.pending.keys().copied());
    for key in &snapshot.deleted {
        active.remove(key);
    }
    if !active.iter().copied().eq(quantized.keys.iter().copied()) {
        return Err(SearchError::InvalidConfig(
            "bundle quantized keys differ from active mutable keys",
        ));
    }
    Ok(())
}

fn validate_prepared(
    metric: DistanceMetric,
    vector: &[f32],
    position: usize,
) -> Result<(), SearchError> {
    let norm = squared_norm(vector, Some(position))?;
    if metric == DistanceMetric::Cosine && norm == 0.0 {
        return Err(SearchError::CorruptSnapshot(
            "cosine bundle contains a zero pending vector",
        ));
    }
    Ok(())
}

fn encode_value(encoder: &mut Encoder, value: &MetadataValue) -> Result<(), SearchError> {
    match value {
        MetadataValue::Bool(value) => {
            encoder.u8(0)?;
            encoder.u8(u8::from(*value))
        }
        MetadataValue::I64(value) => {
            encoder.u8(1)?;
            encoder.bytes(&value.to_le_bytes())
        }
        MetadataValue::U64(value) => {
            encoder.u8(2)?;
            encoder.u64(*value)
        }
        MetadataValue::Text(value) => {
            encoder.u8(3)?;
            encoder.length_prefixed(value.as_bytes())
        }
        MetadataValue::Bytes(value) => {
            encoder.u8(4)?;
            encoder.length_prefixed(value)
        }
    }
}

fn decode_value(decoder: &mut Decoder<'_>) -> Result<MetadataValue, SearchError> {
    match decoder.u8()? {
        0 => match decoder.u8()? {
            0 => Ok(MetadataValue::Bool(false)),
            1 => Ok(MetadataValue::Bool(true)),
            _ => Err(SearchError::CorruptSnapshot(
                "metadata Boolean value is invalid",
            )),
        },
        1 => Ok(MetadataValue::I64(i64::from_le_bytes(
            decoder
                .take(8)?
                .try_into()
                .expect("checked eight-byte metadata value"),
        ))),
        2 => Ok(MetadataValue::U64(decoder.u64()?)),
        3 => Ok(MetadataValue::Text(
            String::from_utf8(decoder.length_prefixed()?.to_vec())
                .map_err(|_| SearchError::CorruptSnapshot("metadata text is not UTF-8"))?,
        )),
        4 => Ok(MetadataValue::Bytes(decoder.length_prefixed()?.to_vec())),
        _ => Err(SearchError::CorruptSnapshot(
            "metadata value tag is unknown",
        )),
    }
}

fn snapshot_bytes(index: &VectorIndex, label: &str) -> Result<Vec<u8>, SearchError> {
    let _ = label;
    index.to_bytes()
}

fn load_snapshot_bytes(bytes: &[u8], label: &str) -> Result<VectorIndex, SearchError> {
    let _ = label;
    VectorIndex::from_bytes(bytes)
}

pub(crate) fn atomic_write(target: &Path, bytes: &[u8]) -> Result<(), SearchError> {
    let parent = target.parent().unwrap_or_else(|| Path::new("."));
    let name = target
        .file_name()
        .ok_or(SearchError::InvalidConfig("bundle path needs a file name"))?;
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_nanos());
    let temporary = parent.join(format!(
        ".{}.{}-{nonce}.tmp",
        name.to_string_lossy(),
        std::process::id()
    ));
    let backup = parent.join(format!(
        ".{}.{}-{nonce}.bak",
        name.to_string_lossy(),
        std::process::id()
    ));
    let result = (|| {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temporary)
            .map_err(|error| SearchError::storage("create bundle", &error))?;
        file.write_all(bytes)
            .map_err(|error| SearchError::storage("write bundle", &error))?;
        file.sync_all()
            .map_err(|error| SearchError::storage("flush bundle", &error))?;
        drop(file);
        if !target.exists() {
            return std::fs::rename(&temporary, target)
                .map_err(|error| SearchError::storage("install bundle", &error));
        }
        std::fs::rename(target, &backup)
            .map_err(|error| SearchError::storage("backup bundle", &error))?;
        match std::fs::rename(&temporary, target) {
            Ok(()) => {
                std::fs::remove_file(&backup)
                    .map_err(|error| SearchError::storage("remove bundle backup", &error))?;
                Ok(())
            }
            Err(error) => {
                let _ = std::fs::rename(&backup, target);
                Err(SearchError::storage("install bundle", &error))
            }
        }
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&temporary);
    }
    result
}

struct Encoder {
    data: Vec<u8>,
}

impl Encoder {
    fn with_header() -> Result<Self, SearchError> {
        let mut data = Vec::new();
        data.try_reserve_exact(HEADER_LEN)
            .map_err(|_| SearchError::AllocationFailed)?;
        data.extend_from_slice(MAGIC);
        data.resize(HEADER_LEN, 0);
        Ok(Self { data })
    }

    fn reserve(&mut self, additional: usize) -> Result<(), SearchError> {
        self.data
            .try_reserve(additional)
            .map_err(|_| SearchError::AllocationFailed)
    }

    fn bytes(&mut self, value: &[u8]) -> Result<(), SearchError> {
        self.reserve(value.len())?;
        self.data.extend_from_slice(value);
        Ok(())
    }

    fn u8(&mut self, value: u8) -> Result<(), SearchError> {
        self.reserve(1)?;
        self.data.push(value);
        Ok(())
    }

    fn u32(&mut self, value: u32) -> Result<(), SearchError> {
        self.bytes(&value.to_le_bytes())
    }

    fn u64(&mut self, value: u64) -> Result<(), SearchError> {
        self.bytes(&value.to_le_bytes())
    }

    fn f32s(&mut self, values: &[f32]) -> Result<(), SearchError> {
        self.reserve(
            values
                .len()
                .checked_mul(std::mem::size_of::<f32>())
                .ok_or(SearchError::CapacityOverflow)?,
        )?;
        for value in values {
            self.data.extend_from_slice(&value.to_bits().to_le_bytes());
        }
        Ok(())
    }

    fn length_prefixed(&mut self, value: &[u8]) -> Result<(), SearchError> {
        self.u64(to_u64(value.len())?)?;
        self.bytes(value)
    }
}

struct Decoder<'a> {
    bytes: &'a [u8],
    cursor: usize,
}

impl<'a> Decoder<'a> {
    const fn new(bytes: &'a [u8], cursor: usize) -> Self {
        Self { bytes, cursor }
    }

    fn take(&mut self, length: usize) -> Result<&'a [u8], SearchError> {
        let end = self
            .cursor
            .checked_add(length)
            .ok_or(SearchError::CapacityOverflow)?;
        let value = self
            .bytes
            .get(self.cursor..end)
            .ok_or(SearchError::CorruptSnapshot("bundle payload is truncated"))?;
        self.cursor = end;
        Ok(value)
    }

    fn u8(&mut self) -> Result<u8, SearchError> {
        Ok(self.take(1)?[0])
    }

    fn u32(&mut self) -> Result<u32, SearchError> {
        Ok(u32::from_le_bytes(
            self.take(4)?
                .try_into()
                .expect("checked four-byte bundle value"),
        ))
    }

    fn u64(&mut self) -> Result<u64, SearchError> {
        Ok(u64::from_le_bytes(
            self.take(8)?
                .try_into()
                .expect("checked eight-byte bundle value"),
        ))
    }

    fn f32s(&mut self, length: usize) -> Result<Vec<f32>, SearchError> {
        let byte_length = length
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or(SearchError::CapacityOverflow)?;
        let bytes = self.take(byte_length)?;
        let mut values = Vec::new();
        values
            .try_reserve_exact(length)
            .map_err(|_| SearchError::AllocationFailed)?;
        values.extend(bytes.chunks_exact(4).map(|chunk| {
            f32::from_bits(u32::from_le_bytes(
                chunk.try_into().expect("four-byte f32 chunk"),
            ))
        }));
        Ok(values)
    }

    fn length_prefixed(&mut self) -> Result<&'a [u8], SearchError> {
        let length = to_usize(self.u64()?)?;
        self.take(length)
    }

    const fn is_finished(&self) -> bool {
        self.cursor == self.bytes.len()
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
            .ok_or(SearchError::CorruptSnapshot("bundle u32 is truncated"))?
            .try_into()
            .expect("checked four-byte header value"),
    ))
}

fn read_u64(bytes: &[u8], offset: usize) -> Result<u64, SearchError> {
    Ok(u64::from_le_bytes(
        bytes
            .get(offset..offset + 8)
            .ok_or(SearchError::CorruptSnapshot("bundle u64 is truncated"))?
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

fn to_u32(value: usize) -> Result<u32, SearchError> {
    u32::try_from(value).map_err(|_| SearchError::CapacityOverflow)
}

fn to_u64(value: usize) -> Result<u64, SearchError> {
    u64::try_from(value).map_err(|_| SearchError::CapacityOverflow)
}

fn to_usize(value: u64) -> Result<usize, SearchError> {
    usize::try_from(value).map_err(|_| SearchError::CapacityOverflow)
}
