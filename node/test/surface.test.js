'use strict'

// Exercises every exported member, every metadata value form, and every
// metadata filter operator, so a broken surface fails here rather than in a
// consumer.

const assert = require('node:assert/strict')
const fs = require('node:fs')
const os = require('node:os')
const path = require('node:path')
const test = require('node:test')
const vector = require('..')

const { MutableVectorIndex, VectorIndex } = vector
const dimensions = 6

function embedding(seed) {
  return Float32Array.from({ length: dimensions }, (_, index) => Math.cos(seed * (index + 1)) + 1.75)
}

function records(count, offset = 0) {
  return Array.from({ length: count }, (_, index) => ({
    key: offset + index + 1,
    vector: embedding(offset + index + 1),
  }))
}

function temporary(name) {
  return path.join(fs.mkdtempSync(path.join(os.tmpdir(), 'weavatrix-vector-surface-')), name)
}

test('exports exactly the documented surface', () => {
  assert.deepEqual(Object.keys(vector).sort(), ['MutableVectorIndex', 'VectorIndex'])
  assert.deepEqual(
    Object.getOwnPropertyNames(VectorIndex.prototype).sort(),
    ['config', 'constructor', 'dimensions', 'estimatedMemoryBytes', 'keys', 'save', 'search', 'searchBatch', 'size', 'vector'],
  )
  assert.deepEqual(
    Object.getOwnPropertyNames(MutableVectorIndex.prototype).sort(),
    [
      'compact', 'config', 'constructor', 'delete', 'deleteBatch', 'deltaSize', 'insert',
      'insertBatch', 'metadata', 'rename', 'save', 'sealDelta', 'sealedSize', 'search',
      'searchFiltered', 'setMetadata', 'shouldCompact', 'size', 'stagedSize', 'upsert',
      'upsertBatch',
    ],
  )
  assert.deepEqual(Object.getOwnPropertyNames(VectorIndex).filter((name) => typeof VectorIndex[name] === 'function').sort(), ['build', 'load', 'readMetadata'])
  assert.deepEqual(Object.getOwnPropertyNames(MutableVectorIndex).filter((name) => typeof MutableVectorIndex[name] === 'function').sort(), ['build', 'load'])
  assert.throws(() => new VectorIndex({}), /VectorIndex.build or VectorIndex.load/)
  assert.throws(() => new MutableVectorIndex({}), /MutableVectorIndex.build or MutableVectorIndex.load/)
})

test('every distance metric builds and ranks', () => {
  for (const metric of ['cosine', 'dot', 'squaredEuclidean']) {
    const index = VectorIndex.build(records(48), { dimensions, metric })
    assert.equal(index.config().metric, metric)
    const hits = index.search(embedding(20), 3, { exact: true })
    assert.equal(hits.length, 3)
    assert.ok(hits.every((hit) => Number.isFinite(hit.distance)), `${metric} distances must be finite`)
    for (let index = 1; index < hits.length; index += 1) {
      assert.ok(hits[index].distance >= hits[index - 1].distance, `${metric} must sort by distance`)
    }
    if (metric !== 'dot') {
      // Dot distance is the negative inner product, so a longer vector in the
      // same direction outranks the identical one. Only the normalized
      // metrics put the query's own vector first.
      assert.equal(hits[0].key, 20, `${metric} must rank the identical vector first`)
      assert.ok(hits[0].distance < 1e-5, `${metric} self-distance must be zero`)
    }
  }
})

test('resolved configuration reports every documented field', () => {
  const index = VectorIndex.build(records(16), {
    dimensions,
    metric: 'cosine',
    connectivity: 8,
    expansionBuild: 32,
    expansionQuery: 16,
    replicas: 2,
    buildThreads: 2,
    queryThreads: 2,
    seed: '12345678901234567890',
  })
  assert.deepEqual(index.config(), {
    dimensions,
    metric: 'cosine',
    connectivity: 8,
    expansionBuild: 32,
    expansionQuery: 16,
    replicas: 2,
    buildThreads: 2,
    queryThreads: 2,
    seed: '12345678901234567890',
  })
  assert.equal(VectorIndex.build(records(4), { dimensions, seed: 7 }).config().seed, '7')
})

test('immutable readers and the batch API agree', () => {
  const index = VectorIndex.build(records(32), { dimensions })
  assert.equal(index.size, 32)
  assert.equal(index.dimensions, dimensions)
  assert.ok(index.estimatedMemoryBytes > 0)

  const keys = index.keys()
  assert.ok(keys instanceof Float64Array)
  assert.deepEqual(Array.from(keys), records(32).map((record) => record.key))

  const stored = index.vector(5)
  assert.ok(stored instanceof Float32Array)
  assert.equal(stored.length, dimensions)
  assert.equal(index.vector(9999), undefined)

  const queries = [embedding(3), embedding(11)]
  const listForm = index.searchBatch(queries, 4)
  const flatForm = index.searchBatch(
    Float32Array.from([...queries[0], ...queries[1]]),
    4,
  )
  assert.deepEqual(listForm, flatForm)
  assert.deepEqual(listForm.map((hits) => hits[0].key), [3, 11])
  assert.deepEqual(listForm[0], index.search(queries[0], 4))
  assert.deepEqual(index.searchBatch([], 4), [])
})

test('search policy widens the graph without changing the exact answer', () => {
  const index = VectorIndex.build(records(200), { dimensions, expansionQuery: 4 })
  const exact = index.search(embedding(77), 5, { exact: true })
  const tuned = index.search(embedding(77), 5, { expansion: 200, routingProbes: 8 })
  assert.deepEqual(tuned.map((hit) => hit.key), exact.map((hit) => hit.key))
  assert.equal(index.search(embedding(77), 5, {})[0].key, 77)
})

test('snapshot round trips through save, readMetadata, and load', () => {
  const file = temporary('surface.wvsv')
  const index = VectorIndex.build(records(24), { dimensions })
  assert.equal(index.save(file), index, 'save must be chainable')

  const metadata = VectorIndex.readMetadata(file)
  assert.deepEqual(Object.keys(metadata).sort(), ['config', 'formatVersion', 'serializedBytes', 'vectorCount'])
  assert.equal(metadata.vectorCount, 24)
  assert.deepEqual(metadata.config, index.config())

  const loaded = VectorIndex.load(file)
  assert.deepEqual(Array.from(loaded.keys()), Array.from(index.keys()))
  fs.rmSync(path.dirname(file), { recursive: true, force: true })
})

test('mutations cover insert, upsert, batches, rename, and delete', () => {
  const index = MutableVectorIndex.build(records(10), { dimensions })
  assert.equal(index.config().dimensions, dimensions)
  assert.equal(index.size, 10)
  assert.equal(index.deltaSize, 0)
  assert.equal(index.stagedSize, 0)
  assert.equal(index.sealedSize, 0)

  assert.equal(index.insert(100, embedding(100)), index, 'insert must be chainable')
  assert.throws(() => index.insert(100, embedding(100)), /duplicate|100/i)
  assert.equal(index.upsert(100, embedding(101)), 'updated')
  assert.equal(index.upsert(101, embedding(101)), 'inserted')
  assert.equal(index.size, 12)

  assert.equal(index.insertBatch(records(3, 200)), index, 'insertBatch must be chainable')
  assert.deepEqual(index.upsertBatch(records(3, 200)), ['updated', 'updated', 'updated'])
  assert.deepEqual(index.upsertBatch(records(2, 300)), ['inserted', 'inserted'])
  assert.equal(index.size, 17)

  assert.equal(index.rename(300 + 1, 400), true)
  assert.equal(index.rename(9999, 500), false)
  assert.equal(index.delete(400), true)
  assert.equal(index.delete(400), false)
  assert.equal(index.deleteBatch([201, 202, 9999]), 2)
  assert.equal(index.size, 14)

  assert.equal(index.shouldCompact(0), true)
  assert.equal(index.shouldCompact(1_000_000), false)
  assert.equal(index.sealDelta(), index, 'sealDelta must be chainable')
  assert.equal(index.stagedSize, 0)
  assert.ok(index.sealedSize > 0)
  assert.equal(index.compact(), index, 'compact must be chainable')
  assert.equal(index.deltaSize, 0)
  assert.equal(index.size, 14)
})

test('metadata accepts every value form and reads it back tagged', () => {
  const index = MutableVectorIndex.build(records(4), { dimensions })
  index.setMetadata(1, {
    lang: 'rust',
    exported: true,
    lines: 42,
    id: { u64: 9007199254740991 },
    digest: { bytes: Uint8Array.of(1, 2, 3) },
  })
  const read = index.metadata(1)
  assert.deepEqual(read.lang, { text: 'rust' })
  assert.deepEqual(read.exported, { bool: true })
  assert.deepEqual(read.lines, { i64: 42 })
  assert.deepEqual(read.id, { u64: 9007199254740991 })
  assert.ok(read.digest.bytes instanceof Uint8Array)
  assert.deepEqual(Array.from(read.digest.bytes), [1, 2, 3])

  // `metadata` reports absence the same way for an unknown key and for a key
  // carrying no fields.
  assert.equal(index.metadata(9999), undefined)
  index.setMetadata(1)
  assert.equal(index.metadata(1), undefined)
  assert.throws(() => index.setMetadata(2, { bad: 1.5 }), /safe integer/)
  assert.throws(() => index.setMetadata(2, { bad: { unknown: 1 } }), /metadata value must be/)
})

test('every metadata filter operator selects the right keys', () => {
  const index = MutableVectorIndex.build(
    Array.from({ length: 8 }, (_, offset) => ({
      key: offset + 1,
      vector: embedding(offset + 1),
      metadata: {
        lang: offset % 2 ? 'rust' : 'typescript',
        lines: offset * 10,
        size: { u64: offset * 100 },
        module: `pkg/${offset}`,
      },
    })),
    { dimensions },
  )
  const keys = (filter) => index.searchFiltered(embedding(1), 8, filter).map((hit) => hit.key).sort((a, b) => a - b)

  assert.deepEqual(keys('all'), [1, 2, 3, 4, 5, 6, 7, 8])
  assert.deepEqual(keys({ exists: 'lang' }), [1, 2, 3, 4, 5, 6, 7, 8])
  assert.deepEqual(keys({ exists: 'missing' }), [])
  assert.deepEqual(keys({ equal: { field: 'lang', value: 'rust' } }), [2, 4, 6, 8])
  assert.deepEqual(keys({ equal: { field: 'lines', value: { i64: 30 } } }), [4])
  assert.deepEqual(keys({ i64Range: { field: 'lines', minimum: 50 } }), [6, 7, 8])
  assert.deepEqual(keys({ i64Range: { field: 'lines', maximum: 10 } }), [1, 2])
  assert.deepEqual(keys({ u64Range: { field: 'size', minimum: 200, maximum: 400 } }), [3, 4, 5])
  assert.deepEqual(keys({ textPrefix: { field: 'module', prefix: 'pkg/1' } }), [2])
  assert.deepEqual(keys({ not: { equal: { field: 'lang', value: 'rust' } } }), [1, 3, 5, 7])
  assert.deepEqual(
    keys({ and: [{ equal: { field: 'lang', value: 'rust' } }, { i64Range: { field: 'lines', minimum: 40 } }] }),
    [6, 8],
  )
  assert.deepEqual(
    keys({ or: [{ equal: { field: 'lines', value: { i64: 0 } } }, { equal: { field: 'lines', value: { i64: 70 } } }] }),
    [1, 8],
  )
  assert.throws(() => keys({ nonsense: 1 }), /unsupported metadata filter operator/)
  assert.throws(() => keys({}), /exactly one operator/)
})

test('mutable state survives save and load', () => {
  const file = temporary('mutable-surface.wvsv')
  const index = MutableVectorIndex.build(records(6), { dimensions })
  index.upsert(500, embedding(500), { lang: 'rust' })
  index.delete(2)
  assert.equal(index.save(file), index, 'save must be chainable')

  const loaded = MutableVectorIndex.load(file)
  assert.equal(loaded.size, index.size)
  assert.deepEqual(loaded.metadata(500), { lang: { text: 'rust' } })
  assert.deepEqual(loaded.config(), index.config())
  assert.deepEqual(
    loaded.search(embedding(500), 3).map((hit) => hit.key),
    index.search(embedding(500), 3).map((hit) => hit.key),
  )
  fs.rmSync(path.dirname(file), { recursive: true, force: true })
})

test('columnar input, plain arrays, and typed arrays are interchangeable', () => {
  const rows = records(12)
  const fromObjects = VectorIndex.build(rows, { dimensions })
  const fromColumns = VectorIndex.build({
    keys: rows.map((row) => row.key),
    vectors: rows.flatMap((row) => Array.from(row.vector)),
  }, { dimensions })
  assert.deepEqual(Array.from(fromColumns.keys()), Array.from(fromObjects.keys()))
  assert.deepEqual(
    fromColumns.search(Array.from(embedding(4)), 3),
    fromObjects.search(embedding(4), 3),
  )
  assert.throws(() => VectorIndex.build([{ key: 1, vector: 'nope' }], { dimensions }), /Float32Array/)
  assert.throws(
    () => VectorIndex.build([{ key: 1, vector: embedding(1) }, { key: 2, vector: Float32Array.of(1) }], { dimensions }),
    /same number of scalars/,
  )
})
