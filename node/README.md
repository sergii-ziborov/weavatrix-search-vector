# weavatrix-search-vector

The persistent, mutable, bounded vector search engine behind Weavatrix, exposed as a native library for Node.js and Bun. It is the Rust `weavatrix-search-vector` core through Node-API—not a JavaScript rewrite, not a server, and not an embedding provider.

## Install

```console
npm install weavatrix-search-vector
# or
bun add weavatrix-search-vector
```

```js
const { VectorIndex } = require('weavatrix-search-vector')

const index = VectorIndex.build(
  [
    { key: 1, vector: Float32Array.of(0.1, 0.9, 0.3, 0.2) },
    { key: 2, vector: Float32Array.of(0.8, 0.1, 0.1, 0.5) },
  ],
  { dimensions: 4, metric: 'cosine' },
)

for (const hit of index.search(Float32Array.of(0.1, 0.9, 0.3, 0.2), 2)) {
  console.log(hit.key, hit.distance)
}

index.save('vectors.wvsv')
```

Records also accept a columnar form — `{ keys, vectors }`, where `vectors` is one flat `Float32Array` of `keys.length * dimensions` scalars — so an embedding batch never has to be split into objects.

## Mutable index with metadata filters

```js
const { MutableVectorIndex } = require('weavatrix-search-vector')

const index = MutableVectorIndex.build(records, { dimensions: 384 })
index.upsert(9001, embedding, { lang: 'rust', lines: 240 })
index.delete(17)

const hits = index.searchFiltered(query, 10, {
  and: [{ equal: { field: 'lang', value: 'rust' } }, { i64Range: { field: 'lines', minimum: 100 } }],
})

if (index.shouldCompact(10_000)) index.compact()
index.save('index.wvsv')
```

Inserts and updates are searched exactly from a bounded delta and deletions are tombstones, so a query never observes a partial rebuild. `sealDelta` folds the delta into an immutable layer and `compact` rebuilds one base from all three.

## Keys and seeds

Vector keys are `u64` in Rust. Here they are JavaScript numbers restricted to integers in `0 … 9007199254740991`; anything else is rejected rather than silently truncated. The HNSW seed does not fit that range, so `config()` reports it as a decimal string and `config.seed` accepts a number or a decimal string.

## Native product boundary

One self-contained npm package supports Node.js 18+ and Bun 1.4+ and includes Windows, macOS, and glibc Linux bindings for x64 and arm64. It has no install script, performs no network download, creates no public platform-package names, downloads no model, and calls no embedding API. Vectors come from the caller.

The surface covers immutable and mutable indexes, cosine/dot/squared-Euclidean metrics, exact and approximate search, per-query recall policy, the parallel batch API, metadata filters, atomic save and load, and snapshot header reads. Scalar quantization stays on the Rust side for now.

## Measured

[`benchmark/RESULTS.md`](benchmark/RESULTS.md) compares exact and approximate search against exact brute-force cosine search in JavaScript, and reports measured recall rather than assuming it. On a clustered 20,000 × 64 corpus the default policy returned the exact answer at 67.11x on Node and 150.41x on Bun; on the adversarial uniform-random corpus the same policy reached 0.636 recall and `{ expansion: 128, routingProbes: 8 }` reached 0.978.

Repository: [Weavatrix/weavatrix-search-vector](https://github.com/Weavatrix/weavatrix-search-vector) · Rust crate: [crates.io/crates/weavatrix-search-vector](https://crates.io/crates/weavatrix-search-vector) · License: [MIT](https://github.com/Weavatrix/weavatrix-search-vector/blob/main/LICENSE)
