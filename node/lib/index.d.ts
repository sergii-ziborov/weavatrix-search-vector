export type DistanceMetric = 'cosine' | 'dot' | 'squaredEuclidean'

export interface IndexConfig {
  /** Scalars in every stored vector and query. Required. */
  dimensions: number
  metric?: DistanceMetric
  connectivity?: number
  expansionBuild?: number
  expansionQuery?: number
  replicas?: number
  buildThreads?: number
  queryThreads?: number
  /** A `u64` seed; pass a decimal string when it exceeds `2^53 - 1`. */
  seed?: number | string
}

/** `config()` reports the resolved policy; `seed` is always a decimal string. */
export interface ResolvedIndexConfig {
  dimensions: number
  metric: DistanceMetric
  connectivity: number
  expansionBuild: number
  expansionQuery: number
  replicas: number
  buildThreads: number
  queryThreads: number
  seed: string
}

export interface SnapshotMetadata {
  formatVersion: number
  vectorCount: number
  serializedBytes: number
  config: ResolvedIndexConfig
}

export interface SearchPolicy {
  /** Minimum graph candidates retained per replica. */
  expansion?: number
  /** Deterministic routing buckets probed after graph traversal. */
  routingProbes?: number
  /** Compares every stored vector instead of traversing the graph. */
  exact?: boolean
}

/** Lower distance is better. Keys are safe integers. */
export interface SearchHit { key: number; distance: number }

export type TaggedMetadataValue =
  | { bool: boolean }
  | { i64: number }
  | { u64: number }
  | { text: string }
  | { bytes: Uint8Array | number[] }

/**
 * A string, boolean, or safe integer is tagged as `text`, `bool`, or `i64`.
 * Use the tagged form for `u64` and `bytes`.
 */
export type MetadataValue = string | boolean | number | TaggedMetadataValue
export type Metadata = Record<string, MetadataValue>
export type ReadMetadata = Record<string, TaggedMetadataValue>

export type MetadataFilter =
  | 'all'
  | { exists: string }
  | { equal: { field: string; value: MetadataValue } }
  | { i64Range: { field: string; minimum?: number | null; maximum?: number | null } }
  | { u64Range: { field: string; minimum?: number | null; maximum?: number | null } }
  | { textPrefix: { field: string; prefix: string } }
  | { and: MetadataFilter[] }
  | { or: MetadataFilter[] }
  | { not: MetadataFilter }

export type VectorLike = Float32Array | ArrayLike<number>

export interface VectorRecord {
  /** An integer between 0 and 9007199254740991. */
  key: number
  vector: VectorLike
  metadata?: Metadata
}

/** Columnar form: `vectors` holds `keys.length * dimensions` scalars. */
export interface ColumnarRecords {
  keys: Float64Array | ArrayLike<number>
  vectors: Float32Array | ArrayLike<number>
  metadata?: (Metadata | null)[]
}

export type RecordInput = VectorRecord[] | ColumnarRecords

export type MutationOutcome = 'inserted' | 'updated'

export declare class VectorIndex {
  static build(records: RecordInput, config: IndexConfig): VectorIndex
  static load(path: string): VectorIndex
  static readMetadata(path: string): SnapshotMetadata
  readonly size: number
  readonly dimensions: number
  readonly estimatedMemoryBytes: number
  config(): ResolvedIndexConfig
  keys(): Float64Array
  vector(key: number): Float32Array | undefined
  search(query: VectorLike, count: number, policy?: SearchPolicy): SearchHit[]
  searchBatch(queries: VectorLike[] | Float32Array, count: number, policy?: SearchPolicy): SearchHit[][]
  save(path: string): this
}

export declare class MutableVectorIndex {
  static build(records: RecordInput, config: IndexConfig): MutableVectorIndex
  static load(path: string): MutableVectorIndex
  readonly size: number
  readonly deltaSize: number
  readonly stagedSize: number
  readonly sealedSize: number
  config(): ResolvedIndexConfig
  insert(key: number, vector: VectorLike, metadata?: Metadata): this
  upsert(key: number, vector: VectorLike, metadata?: Metadata): MutationOutcome
  insertBatch(records: RecordInput): this
  upsertBatch(records: RecordInput): MutationOutcome[]
  delete(key: number): boolean
  deleteBatch(keys: Float64Array | ArrayLike<number>): number
  rename(from: number, to: number): boolean
  setMetadata(key: number, metadata?: Metadata): this
  /** `undefined` for an unknown key and for a key carrying no fields. */
  metadata(key: number): ReadMetadata | undefined
  search(query: VectorLike, count: number): SearchHit[]
  searchFiltered(query: VectorLike, count: number, filter: MetadataFilter): SearchHit[]
  sealDelta(): this
  compact(): this
  shouldCompact(maximumDelta: number): boolean
  save(path: string): this
}
