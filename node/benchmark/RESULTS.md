# Node.js and Bun benchmark snapshot

Measured on 2026-08-24 on Windows x64 with 20,000 vectors of 64 dimensions, 50
queries, and K = 10. The competitor is exact brute-force cosine search written
in JavaScript over the same one-off normalized `Float32Array` buffer — what a
Node or Bun project writes when it has no vector index. Values are medians of
seven measured rounds after two warm-up rounds, with execution order
alternating per round.

Recall is measured, not assumed: the exact answer is computed by the
JavaScript baseline, the exact Weavatrix path must return the identical key
list before anything is timed, and every approximate row reports its overlap
with that answer.

## Clustered corpus (200 centroids, spread 0.35)

This stands in for real embeddings, which cluster.

| Contract | Runtime | Weavatrix | JS brute force | Recall | Result |
| --- | --- | ---: | ---: | ---: | ---: |
| Exact top-K, identical keys | Node 24.15.0 | 10.504 ms | 135.787 ms | 1.000 | 12.93x faster |
| Approximate, default policy | Node 24.15.0 | 2.417 ms | 162.208 ms | 1.000 | 67.11x faster |
| Approximate, expansion 128 + 8 probes | Node 24.15.0 | 7.035 ms | 162.208 ms | 1.000 | 23.06x faster |
| Approximate, batch API | Node 24.15.0 | 1.339 ms | 162.208 ms | 1.000 | 121.14x faster |
| Exact top-K, identical keys | Bun 1.3.14 | 19.789 ms | 310.702 ms | 1.000 | 15.70x faster |
| Approximate, default policy | Bun 1.3.14 | 2.061 ms | 309.986 ms | 1.000 | 150.41x faster |
| Approximate, expansion 128 + 8 probes | Bun 1.3.14 | 4.840 ms | 309.986 ms | 1.000 | 64.05x faster |
| Approximate, batch API | Bun 1.3.14 | 1.582 ms | 309.986 ms | 1.000 | 195.95x faster |

Index build took 220.958 ms on Node and 299.577 ms on Bun for 12,343,488
estimated resident bytes. On this corpus the default query policy already
returns the exact answer, so raising expansion only costs time.

## Uniform random corpus (the adversarial case)

Uniform random vectors in 64 dimensions are close to mutually orthogonal,
which is the worst case for any graph index. Published here so the default
policy's recall is not mistaken for a universal number.

| Contract | Runtime | Weavatrix | JS brute force | Recall | Result |
| --- | --- | ---: | ---: | ---: | ---: |
| Exact top-K, identical keys | Node 24.15.0 | 8.697 ms | 147.676 ms | 1.000 | 16.98x faster |
| Approximate, default policy | Node 24.15.0 | 3.344 ms | 168.954 ms | 0.636 | 50.52x faster |
| Approximate, expansion 128 + 8 probes | Node 24.15.0 | 11.170 ms | 168.954 ms | 0.978 | 15.13x faster |
| Approximate, batch API | Node 24.15.0 | 1.713 ms | 168.954 ms | 0.636 | 98.63x faster |
| Exact top-K, identical keys | Bun 1.3.14 | 10.688 ms | 242.795 ms | 1.000 | 22.72x faster |
| Approximate, default policy | Bun 1.3.14 | 6.700 ms | 381.590 ms | 0.636 | 56.95x faster |
| Approximate, expansion 128 + 8 probes | Bun 1.3.14 | 28.939 ms | 381.590 ms | 0.978 | 13.19x faster |
| Approximate, batch API | Bun 1.3.14 | 3.151 ms | 381.590 ms | 0.636 | 121.10x faster |

Here the default policy loses more than a third of the true neighbours and
`{ expansion: 128, routingProbes: 8 }` recovers 0.978 of them at roughly three
times the query cost. The exact path stays available and still beats the
JavaScript baseline by 16.98x on Node and 22.72x on Bun.

Reproduce from `node/`:

```console
npm ci
npm run build
npm run bench
```

```console
WV_VECTOR_CORPUS=uniform npm run bench
```

`WV_VECTOR_COUNT`, `WV_VECTOR_DIMENSIONS`, `WV_VECTOR_QUERIES`,
`WV_VECTOR_K`, `WV_VECTOR_CLUSTERS`, and `WV_VECTOR_ROUNDS` change the shape of
the corpus. CPU, memory bandwidth, thread count, and JavaScript engine version
can materially change these timings. Treat them as a reproducible snapshot,
not a universal result.
