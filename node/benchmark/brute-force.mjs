// Output-equivalent comparison against exact brute-force nearest neighbours
// in JavaScript, which is what a Node or Bun project writes when it has no
// vector index.
//
// The exact contract must return the identical key list from both sides before
// either is timed. The approximate contract reports measured recall against
// that same exact answer rather than assuming it.
import { performance } from 'node:perf_hooks'
import { createRequire } from 'node:module'

const require = createRequire(import.meta.url)
const { VectorIndex } = require('../lib/index.js')

const count = Number(process.env.WV_VECTOR_COUNT ?? 20_000)
const dimensions = Number(process.env.WV_VECTOR_DIMENSIONS ?? 64)
const queries = Number(process.env.WV_VECTOR_QUERIES ?? 50)
const neighbours = Number(process.env.WV_VECTOR_K ?? 10)
const rounds = Number(process.env.WV_VECTOR_ROUNDS ?? 7)

// A deterministic 32-bit LCG keeps the corpus reproducible across runs.
let state = 0x2545_f491
function random() {
  state = (Math.imul(state, 1_664_525) + 1_013_904_223) >>> 0
  return state / 4_294_967_296
}

function normalize(vector) {
  let squared = 0
  for (let index = 0; index < vector.length; index += 1) squared += vector[index] * vector[index]
  const scale = 1 / Math.sqrt(squared)
  const unit = new Float32Array(vector.length)
  for (let index = 0; index < vector.length; index += 1) unit[index] = vector[index] * scale
  return unit
}

// Clustered vectors stand in for real embeddings. Uniform random vectors in
// this many dimensions are close to mutually orthogonal, which is the worst
// case for every graph index and not what embeddings look like; run
// `WV_VECTOR_CORPUS=uniform` to measure that case instead.
const corpus = process.env.WV_VECTOR_CORPUS === 'uniform' ? 'uniform' : 'clustered'
const clusters = corpus === 'uniform' ? 0 : Number(process.env.WV_VECTOR_CLUSTERS ?? 200)
const centroids = Array.from({ length: clusters }, () =>
  Float32Array.from({ length: dimensions }, () => random() * 2 - 1))

function sample(index) {
  if (corpus === 'uniform') {
    return Float32Array.from({ length: dimensions }, () => random() * 2 - 1)
  }
  return Float32Array.from(centroids[index % clusters], (value) => value + (random() * 2 - 1) * 0.35)
}

const vectors = new Float32Array(count * dimensions)
for (let index = 0; index < count; index += 1) {
  vectors.set(sample(index), index * dimensions)
}
const keys = Float64Array.from({ length: count }, (_, index) => index + 1)
const queryVectors = Array.from({ length: queries }, (_, index) => normalize(sample(index * 7)))

// The JavaScript baseline gets the same one-off normalization the index does.
const unitVectors = new Float32Array(count * dimensions)
for (let index = 0; index < count; index += 1) {
  unitVectors.set(normalize(vectors.subarray(index * dimensions, (index + 1) * dimensions)), index * dimensions)
}

function bruteForce() {
  const answers = []
  for (const query of queryVectors) {
    const best = []
    for (let index = 0; index < count; index += 1) {
      let dot = 0
      const offset = index * dimensions
      for (let axis = 0; axis < dimensions; axis += 1) dot += unitVectors[offset + axis] * query[axis]
      const distance = 1 - dot
      if (best.length < neighbours || distance < best[best.length - 1].distance) {
        best.push({ key: index + 1, distance })
        best.sort((left, right) => left.distance - right.distance || left.key - right.key)
        if (best.length > neighbours) best.pop()
      }
    }
    answers.push(best.map((hit) => hit.key))
  }
  return answers
}

const started = performance.now()
const index = VectorIndex.build({ keys, vectors }, { dimensions, metric: 'cosine' })
const buildMs = Number((performance.now() - started).toFixed(3))

const highRecall = { expansion: 128, routingProbes: 8 }
const exact = () => queryVectors.map((query) => index.search(query, neighbours, { exact: true }).map((hit) => hit.key))
const approximate = () => queryVectors.map((query) => index.search(query, neighbours).map((hit) => hit.key))
const tuned = () => queryVectors.map((query) => index.search(query, neighbours, highRecall).map((hit) => hit.key))
const batched = () => index.searchBatch(queryVectors, neighbours).map((hits) => hits.map((hit) => hit.key))

const expected = bruteForce()
if (JSON.stringify(exact()) !== JSON.stringify(expected)) {
  throw new Error('exact parity failed')
}
if (JSON.stringify(batched()) !== JSON.stringify(approximate())) {
  throw new Error('batch parity failed')
}

function recallOf(answers) {
  let hits = 0
  for (let query = 0; query < expected.length; query += 1) {
    const truth = new Set(expected[query])
    for (const key of answers[query]) if (truth.has(key)) hits += 1
  }
  return Number((hits / (expected.length * neighbours)).toFixed(4))
}

const recall = recallOf(approximate())
const tunedRecall = recallOf(tuned())

function time(operation) {
  const start = performance.now()
  operation()
  return performance.now() - start
}

function median(samples) {
  const sorted = [...samples].sort((left, right) => left - right)
  return Number(sorted[Math.floor(sorted.length / 2)].toFixed(3))
}

function measurePair(left, right) {
  const leftSamples = []
  const rightSamples = []
  for (let round = 0; round < rounds + 2; round += 1) {
    let leftElapsed
    let rightElapsed
    if (round % 2 === 0) {
      leftElapsed = time(left)
      rightElapsed = time(right)
    } else {
      rightElapsed = time(right)
      leftElapsed = time(left)
    }
    if (round >= 2) {
      leftSamples.push(leftElapsed)
      rightSamples.push(rightElapsed)
    }
  }
  return [median(leftSamples), median(rightSamples)]
}

const [exactMs, baselineMs] = measurePair(exact, bruteForce)
const [approximateMs, repeatBaselineMs] = measurePair(approximate, bruteForce)
const [tunedMs] = measurePair(tuned, () => {})
const [batchMs] = measurePair(batched, () => {})

console.log(JSON.stringify({
  runtime: process.versions.bun ? `bun ${process.versions.bun}` : `node ${process.version}`,
  corpus,
  vectors: count,
  dimensions,
  clusters,
  queries,
  neighbours,
  rounds,
  buildMs,
  estimatedMemoryBytes: index.estimatedMemoryBytes,
  results: [
    {
      contract: 'exact top-K: identical key list from both sides',
      weavatrixMs: exactMs,
      baselineMs,
      ratio: Number((baselineMs / exactMs).toFixed(2)),
      recall: 1,
    },
    {
      contract: 'approximate top-K through the HNSW graph, default policy',
      weavatrixMs: approximateMs,
      baselineMs: repeatBaselineMs,
      ratio: Number((repeatBaselineMs / approximateMs).toFixed(2)),
      recall,
    },
    {
      contract: 'approximate top-K with expansion 128 and 8 routing probes',
      weavatrixMs: tunedMs,
      baselineMs: repeatBaselineMs,
      ratio: Number((repeatBaselineMs / tunedMs).toFixed(2)),
      recall: tunedRecall,
    },
    {
      contract: 'approximate top-K through the parallel batch API, default policy',
      weavatrixMs: batchMs,
      baselineMs: repeatBaselineMs,
      ratio: Number((repeatBaselineMs / batchMs).toFixed(2)),
      recall,
    },
  ],
}, null, 2))
