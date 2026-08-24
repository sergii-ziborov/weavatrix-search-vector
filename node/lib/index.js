'use strict'

const native = require('../index.js')

const VALUE_TAGS = ['bool', 'i64', 'u64', 'text', 'bytes']

function toFloat32(vector, label = 'vector') {
  if (vector instanceof Float32Array) {
    return vector
  }
  if (ArrayBuffer.isView(vector) || Array.isArray(vector)) {
    return Float32Array.from(vector)
  }
  throw new TypeError(`${label} must be a Float32Array or an array of numbers`)
}

function toFloat64(keys) {
  if (keys instanceof Float64Array) {
    return keys
  }
  if (ArrayBuffer.isView(keys) || Array.isArray(keys)) {
    return Float64Array.from(keys)
  }
  throw new TypeError('keys must be a Float64Array or an array of numbers')
}

function normalizeValue(value) {
  if (typeof value === 'string') {
    return { text: value }
  }
  if (typeof value === 'boolean') {
    return { bool: value }
  }
  if (typeof value === 'number') {
    if (!Number.isSafeInteger(value)) {
      throw new TypeError('a numeric metadata value must be a safe integer; tag it as { u64 } or { i64 }')
    }
    return { i64: value }
  }
  if (value != null && typeof value === 'object') {
    const tags = Object.keys(value)
    if (tags.length === 1 && VALUE_TAGS.includes(tags[0])) {
      const tagged = tags[0] === 'bytes' ? { bytes: Array.from(value.bytes) } : value
      return tagged
    }
  }
  throw new TypeError('a metadata value must be a string, boolean, safe integer, or one of { bool | i64 | u64 | text | bytes }')
}

function normalizeMetadata(metadata) {
  if (metadata == null) {
    return undefined
  }
  const fields = {}
  for (const [field, value] of Object.entries(metadata)) {
    fields[field] = normalizeValue(value)
  }
  return JSON.stringify(fields)
}

function denormalizeMetadata(encoded) {
  if (encoded == null) {
    return undefined
  }
  const fields = {}
  for (const [field, value] of Object.entries(JSON.parse(encoded))) {
    fields[field] = value.bytes === undefined ? value : { bytes: Uint8Array.from(value.bytes) }
  }
  return fields
}

/** Accepts `[{ key, vector, metadata }]` or `{ keys, vectors, metadata }`. */
function normalizeRecords(records) {
  if (Array.isArray(records)) {
    const keys = Float64Array.from(records.map((record) => record.key))
    const dimensions = records.length === 0 ? 0 : toFloat32(records[0].vector).length
    const vectors = new Float32Array(records.length * dimensions)
    let hasMetadata = false
    const metadata = records.map((record, index) => {
      const vector = toFloat32(record.vector)
      if (vector.length !== dimensions) {
        throw new TypeError('every record vector must carry the same number of scalars')
      }
      vectors.set(vector, index * dimensions)
      if (record.metadata != null) {
        hasMetadata = true
        const fields = {}
        for (const [field, value] of Object.entries(record.metadata)) {
          fields[field] = normalizeValue(value)
        }
        return fields
      }
      return null
    })
    return { keys, vectors, metadata: hasMetadata ? JSON.stringify(metadata) : undefined }
  }
  if (records == null || typeof records !== 'object') {
    throw new TypeError('records must be an array or { keys, vectors }')
  }
  const keys = toFloat64(records.keys)
  const vectors = toFloat32(records.vectors, 'vectors')
  const metadata = records.metadata == null
    ? undefined
    : JSON.stringify(records.metadata.map((entry) => {
      if (entry == null) return null
      const fields = {}
      for (const [field, value] of Object.entries(entry)) {
        fields[field] = normalizeValue(value)
      }
      return fields
    }))
  return { keys, vectors, metadata }
}

/** Normalizes metadata-value shorthands inside a filter tree. */
function normalizeFilter(filter) {
  if (filter === 'all') {
    return 'all'
  }
  if (filter == null || typeof filter !== 'object' || Object.keys(filter).length !== 1) {
    throw new TypeError("a filter must be 'all' or an object with exactly one operator")
  }
  const [operator] = Object.keys(filter)
  switch (operator) {
    case 'equal':
      return { equal: { field: filter.equal.field, value: normalizeValue(filter.equal.value) } }
    case 'and':
      return { and: filter.and.map(normalizeFilter) }
    case 'or':
      return { or: filter.or.map(normalizeFilter) }
    case 'not':
      return { not: normalizeFilter(filter.not) }
    case 'exists':
    case 'i64Range':
    case 'u64Range':
    case 'textPrefix':
      return filter
    default:
      throw new TypeError(`unsupported metadata filter operator: ${operator}`)
  }
}

function decodeHits(flat) {
  const hits = new Array(flat.length / 2)
  for (let index = 0; index < hits.length; index += 1) {
    hits[index] = { key: flat[index * 2], distance: flat[index * 2 + 1] }
  }
  return hits
}

function encodePolicy(policy) {
  return policy == null ? undefined : JSON.stringify(policy)
}

class VectorIndex {
  constructor(handle) {
    if (!(handle instanceof native.NativeVectorIndex)) {
      throw new TypeError('use VectorIndex.build or VectorIndex.load')
    }
    this._native = handle
  }

  static build(records, config) {
    const { keys, vectors } = normalizeRecords(records)
    return new VectorIndex(native.NativeVectorIndex.build(keys, vectors, JSON.stringify(config)))
  }

  static load(path) {
    return new VectorIndex(native.NativeVectorIndex.load(path))
  }

  static readMetadata(path) {
    return JSON.parse(native.NativeVectorIndex.readMetadata(path))
  }

  get size() {
    return this._native.size
  }

  get dimensions() {
    return this._native.dimensions
  }

  get estimatedMemoryBytes() {
    return this._native.estimatedMemoryBytes
  }

  config() {
    return JSON.parse(this._native.configJson())
  }

  keys() {
    return this._native.keys()
  }

  vector(key) {
    return this._native.vector(key) ?? undefined
  }

  search(query, count, policy) {
    return decodeHits(this._native.search(toFloat32(query, 'query'), count, encodePolicy(policy)))
  }

  searchBatch(queries, count, policy) {
    const dimensions = this.dimensions
    const flat = queries instanceof Float32Array
      ? queries
      : (() => {
        const buffer = new Float32Array(queries.length * dimensions)
        queries.forEach((query, index) => buffer.set(toFloat32(query, 'query'), index * dimensions))
        return buffer
      })()
    const result = this._native.searchBatch(flat, count, encodePolicy(policy))
    const batches = []
    let offset = 0
    for (const size of result.counts) {
      batches.push(decodeHits(result.flat.subarray(offset, offset + size * 2)))
      offset += size * 2
    }
    return batches
  }

  save(path) {
    this._native.save(path)
    return this
  }
}

class MutableVectorIndex {
  constructor(handle) {
    if (!(handle instanceof native.NativeMutableIndex)) {
      throw new TypeError('use MutableVectorIndex.build or MutableVectorIndex.load')
    }
    this._native = handle
  }

  static build(records, config) {
    const { keys, vectors, metadata } = normalizeRecords(records)
    return new MutableVectorIndex(
      native.NativeMutableIndex.build(keys, vectors, JSON.stringify(config), metadata),
    )
  }

  static load(path) {
    return new MutableVectorIndex(native.NativeMutableIndex.load(path))
  }

  get size() {
    return this._native.size
  }

  get deltaSize() {
    return this._native.deltaSize
  }

  get stagedSize() {
    return this._native.stagedSize
  }

  get sealedSize() {
    return this._native.sealedSize
  }

  config() {
    return JSON.parse(this._native.configJson())
  }

  insert(key, vector, metadata) {
    this._native.insert(key, toFloat32(vector), normalizeMetadata(metadata))
    return this
  }

  upsert(key, vector, metadata) {
    return this._native.upsert(key, toFloat32(vector), normalizeMetadata(metadata))
  }

  insertBatch(records) {
    const { keys, vectors, metadata } = normalizeRecords(records)
    this._native.insertBatch(keys, vectors, metadata)
    return this
  }

  upsertBatch(records) {
    const { keys, vectors, metadata } = normalizeRecords(records)
    return this._native.upsertBatch(keys, vectors, metadata)
  }

  delete(key) {
    return this._native.delete(key)
  }

  deleteBatch(keys) {
    return this._native.deleteBatch(toFloat64(keys))
  }

  rename(from, to) {
    return this._native.rename(from, to)
  }

  setMetadata(key, metadata) {
    this._native.setMetadata(key, normalizeMetadata(metadata))
    return this
  }

  metadata(key) {
    return denormalizeMetadata(this._native.metadataJson(key))
  }

  search(query, count) {
    return decodeHits(this._native.search(toFloat32(query, 'query'), count))
  }

  searchFiltered(query, count, filter) {
    return decodeHits(this._native.searchFiltered(
      toFloat32(query, 'query'),
      count,
      JSON.stringify(normalizeFilter(filter)),
    ))
  }

  sealDelta() {
    this._native.sealDelta()
    return this
  }

  compact() {
    this._native.compact()
    return this
  }

  shouldCompact(maximumDelta) {
    return this._native.shouldCompact(maximumDelta)
  }

  save(path) {
    this._native.save(path)
    return this
  }
}

module.exports = { VectorIndex, MutableVectorIndex }
