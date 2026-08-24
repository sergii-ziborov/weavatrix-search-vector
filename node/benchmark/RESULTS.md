# Node.js and Bun benchmark snapshot

This file is generated. Every number below was produced by the
[weavatrix-benchmarks](https://github.com/Weavatrix/weavatrix-benchmarks)
harness and copied out of its recorded run; none of it is typed by hand.
That repository states the rules every suite obeys, including what each
row had to prove equal before it was allowed to be timed.

**Question.** How fast are nearest neighbours, and how much recall does the approximate path actually keep?

**Competitor.** `exact brute force in JavaScript`

| Property | Value |
| --- | --- |
| Measured | 2026-08-24 |
| Platform | win32 x64, 10.0.26200 |
| CPU | Intel(R) Core(TM) Ultra 7 255U (14 logical cores) |
| Memory | 47.5 GiB |
| Rounds | 7 measured, after 2 warm-ups, alternating order, median reported |
| Independent runs | 3 per suite, each in a fresh process; the table shows the median and the spread |
| Package | weavatrix-search-vector 0.3.2 |

## node 24.15.0

Corpus: `[{"count":20000,"dimensions":64,"queries":50,"neighbours":10,"clusters":200,"corpus":"clustered"},{"count":20000,"dimensions":64,"queries":50,"neighbours":10,"clusters":200,"corpus":"uniform"}]`

| Contract | Parity | Weavatrix | Competitor | Recall | Result |
| --- | --- | ---: | ---: | ---: | ---: |
| clustered: exact top-K | identical key list | 9.387 ms | 79.107 ms | 1.000 | Weavatrix 8.43x faster (8.43x–8.58x) |
| clustered: approximate top-K, default policy | measured against the exact answer | 1.959 ms | 81.242 ms | 1.000 | Weavatrix 41.64x faster (38.83x–47.76x) |
| clustered: approximate top-K, expansion 128 and 8 routing probes | measured against the exact answer | 4.517 ms | 81.242 ms | 1.000 | Weavatrix 17.99x faster (13.54x–21.05x) |
| clustered: approximate top-K through the parallel batch API | measured against the exact answer | 1.393 ms | 81.242 ms | 1.000 | Weavatrix 58.45x faster (54.61x–59.99x) |
| uniform: exact top-K | identical key list | 8.479 ms | 79.682 ms | 1.000 | Weavatrix 9.40x faster (9.06x–10.22x) |
| uniform: approximate top-K, default policy | measured against the exact answer | 3.334 ms | 76.135 ms | 0.644 | Weavatrix 22.51x faster (19.06x–26.12x) |
| uniform: approximate top-K, expansion 128 and 8 routing probes | measured against the exact answer | 9.159 ms | 76.135 ms | 0.960 | Weavatrix 8.70x faster (7.18x–9.62x) |
| uniform: approximate top-K through the parallel batch API | measured against the exact answer | 1.681 ms | 76.135 ms | 0.644 | Weavatrix 44.91x faster (36.60x–45.29x) |

## bun 1.3.14

Corpus: `[{"count":20000,"dimensions":64,"queries":50,"neighbours":10,"clusters":200,"corpus":"clustered"},{"count":20000,"dimensions":64,"queries":50,"neighbours":10,"clusters":200,"corpus":"uniform"}]`

| Contract | Parity | Weavatrix | Competitor | Recall | Result |
| --- | --- | ---: | ---: | ---: | ---: |
| clustered: exact top-K | identical key list | 8.370 ms | 69.729 ms | 1.000 | Weavatrix 8.33x faster (8.02x–8.65x) |
| clustered: approximate top-K, default policy | measured against the exact answer | 1.850 ms | 67.518 ms | 1.000 | Weavatrix 37.19x faster (36.50x–38.10x) |
| clustered: approximate top-K, expansion 128 and 8 routing probes | measured against the exact answer | 3.319 ms | 67.518 ms | 1.000 | Weavatrix 20.04x faster (13.60x–20.34x) |
| clustered: approximate top-K through the parallel batch API | measured against the exact answer | 1.332 ms | 67.518 ms | 1.000 | Weavatrix 49.99x faster (49.90x–54.44x) |
| uniform: exact top-K | identical key list | 8.896 ms | 66.464 ms | 1.000 | Weavatrix 7.33x faster (7.12x–7.70x) |
| uniform: approximate top-K, default policy | measured against the exact answer | 3.373 ms | 61.806 ms | 0.644 | Weavatrix 18.95x faster (18.12x–24.04x) |
| uniform: approximate top-K, expansion 128 and 8 routing probes | measured against the exact answer | 8.204 ms | 61.806 ms | 0.960 | Weavatrix 7.51x faster (6.69x–9.04x) |
| uniform: approximate top-K through the parallel batch API | measured against the exact answer | 1.613 ms | 61.806 ms | 0.644 | Weavatrix 39.86x faster (37.89x–40.96x) |

## Reading these rows

- The clustered corpus stands in for real embeddings, which cluster.
- Recall is measured, not assumed: the JavaScript baseline computes the exact answer, the exact Weavatrix path must return the identical key list before anything is timed, and every approximate row reports its overlap with that answer.
- Uniform random vectors in this many dimensions are close to mutually orthogonal, which is the worst case for any graph index; this corpus exists so the default policy's recall is not mistaken for a universal number.

## Reproduce

```console
git clone https://github.com/Weavatrix/weavatrix-benchmarks
cd weavatrix-benchmarks && npm ci
node run.mjs --suite=search-vector
bun run.mjs --suite=search-vector
node export.mjs
```

CPU, memory bandwidth, filesystem, antivirus, and JavaScript engine
version all move these timings. Treat them as a reproducible snapshot of
the environment above, not as a universal result.
