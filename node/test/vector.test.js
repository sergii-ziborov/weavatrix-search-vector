'use strict'

const assert = require('node:assert/strict')
const fs = require('node:fs')
const os = require('node:os')
const path = require('node:path')
const test = require('node:test')
const { MutableVectorIndex, VectorIndex } = require('..')

const dimensions = 8
const config = { dimensions, metric: 'cosine', expansionQuery: 64 }

function vector(seed) {
  return Float32Array.from({ length: dimensions }, (_, index) => Math.sin(seed * (index + 1)) + 1.5)
}

function records(count) {
  return Array.from({ length: count }, (_, index) => ({ key: index + 1, vector: vector(index + 1) }))
}

function temporary(name) {
  return path.join(fs.mkdtempSync(path.join(os.tmpdir(), 'weavatrix-vector-test-')), name)
}

test('builds an index and returns exact nearest neighbours', () => {
  const index = VectorIndex.build(records(256), config)
  assert.equal(index.size, 256)
  assert.equal(index.dimensions, dimensions)
  assert.ok(index.estimatedMemoryBytes > 0)
  assert.equal(index.config().metric, 'cosine')
  assert.equal(index.config().seed, '7640891576956012809')

  const hits = index.search(vector(42), 5)
  assert.equal(hits.length, 5)
  assert.equal(hits[0].key, 42)
  assert.ok(hits[0].distance < 1e-6)
  assert.deepEqual(hits, index.search(vector(42), 5, { exact: true }))
  assert.deepEqual(Array.from(index.keys()).slice(0, 3), [1, 2, 3])
  assert.equal(index.vector(42).length, dimensions)
  assert.equal(index.vector(9999), undefined)
})

test('accepts columnar input and searches batches', () => {
  const rows = records(64)
  const columnar = {
    keys: Float64Array.from(rows.map((row) => row.key)),
    vectors: Float32Array.from(rows.flatMap((row) => Array.from(row.vector))),
  }
  const index = VectorIndex.build(columnar, config)
  assert.equal(index.size, 64)

  const batches = index.searchBatch([vector(3), vector(17), vector(50)], 2)
  assert.deepEqual(batches.map((hits) => hits[0].key), [3, 17, 50])
  assert.deepEqual(batches.map((hits) => hits.length), [2, 2, 2])
})

test('saves, reads metadata, and reloads a snapshot', () => {
  const file = temporary('vectors.wvsv')
  const index = VectorIndex.build(records(128), config)
  index.save(file)

  const metadata = VectorIndex.readMetadata(file)
  assert.equal(metadata.vectorCount, 128)
  assert.equal(metadata.config.dimensions, dimensions)
  assert.ok(metadata.serializedBytes > 0)

  const reopened = VectorIndex.load(file)
  assert.equal(reopened.size, 128)
  assert.deepEqual(
    reopened.search(vector(7), 3).map((hit) => hit.key),
    index.search(vector(7), 3).map((hit) => hit.key),
  )
  fs.rmSync(path.dirname(file), { recursive: true, force: true })
})

test('mutates, filters on metadata, and persists a mutable index', () => {
  const index = MutableVectorIndex.build(
    records(32).map((record) => ({ ...record, metadata: { lang: record.key % 2 ? 'rust' : 'typescript' } })),
    config,
  )
  assert.equal(index.size, 32)
  assert.equal(index.deltaSize, 0)

  assert.equal(index.upsert(100, vector(100), { lang: 'rust', lines: 42 }), 'inserted')
  assert.equal(index.upsert(100, vector(100), { lang: 'rust', lines: 43 }), 'updated')
  assert.equal(index.size, 33)
  assert.equal(index.stagedSize, 1)
  assert.deepEqual(index.metadata(100), { lang: { text: 'rust' }, lines: { i64: 43 } })

  const rust = index.searchFiltered(vector(100), 5, { equal: { field: 'lang', value: 'rust' } })
  assert.equal(rust[0].key, 100)
  assert.ok(rust.every((hit) => hit.key === 100 || hit.key % 2 === 1))

  const typescript = index.searchFiltered(vector(2), 3, {
    and: [{ equal: { field: 'lang', value: 'typescript' } }, { exists: 'lang' }],
  })
  assert.ok(typescript.every((hit) => hit.key % 2 === 0))

  assert.equal(index.delete(100), true)
  assert.equal(index.delete(100), false)
  assert.equal(index.size, 32)
  assert.equal(index.rename(1, 900), true)
  assert.equal(index.search(vector(1), 1)[0].key, 900)

  index.sealDelta()
  assert.equal(index.stagedSize, 0)
  index.compact()
  assert.equal(index.deltaSize, 0)
  assert.equal(index.size, 32)

  const file = temporary('mutable.wvsv')
  index.save(file)
  const reloaded = MutableVectorIndex.load(file)
  assert.equal(reloaded.size, 32)
  assert.deepEqual(reloaded.metadata(3), { lang: { text: 'rust' } })
  assert.deepEqual(
    reloaded.search(vector(5), 3).map((hit) => hit.key),
    index.search(vector(5), 3).map((hit) => hit.key),
  )
  fs.rmSync(path.dirname(file), { recursive: true, force: true })
})

test('rejects unusable keys, dimensions, and configuration', () => {
  assert.throws(() => VectorIndex.build([{ key: 1.5, vector: vector(1) }], config), /vector key must be an integer/)
  assert.throws(() => VectorIndex.build([{ key: 2 ** 53, vector: vector(1) }], config), /vector key must be an integer/)
  assert.throws(() => VectorIndex.build(records(4), { dimensions: 3 }), /expected 12 scalars/)
  assert.throws(() => VectorIndex.build(records(4), {}), /dimensions is required/)
  assert.throws(() => VectorIndex.build(records(4), { dimensions, metric: 'manhattan' }), /unsupported distance metric/)
  const index = VectorIndex.build(records(4), config)
  assert.throws(() => index.search(Float32Array.of(1, 2), 1), /dimension/i)
})
