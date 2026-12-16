# ParquetRewriter

This tool is a general-purpose Parquet Rewriter: it takes an input Parquet file and a set of specified configuration options, and produces an output Parquet file with the same logical content but different physical layout. The rewriter is built entirely on top of Apache Arrow Rust :heart:, with the goal of offering far more flexible configurability than [existing tools](https://github.com/apache/arrow-rs/blob/main/parquet/src/bin/parquet-rewrite.rs).

This tool represents our first step toward studying how Parquet configuration choices influence read performance during query execution. We also believe that default configurations from other rewriters do not fit all use cases and are often suboptimal. We also expect that different hardware -- CPUs, GPUs, FPGAs -- may benefit from different configurations. Therefore, we welcome pull requests for additional options tailored to your hardware.

## CLI Reference

```Bash
# Basic Example
cargo run --release -- --input <FILE> --output <FILE> [OPTIONS]
```

**Essential Options:**

- `--input`, `--output`: Paths to source and destination files.
- `--page-count <N>`: Target pages per row group (Default: `0` [auto]).
- `--row-group-precise-row-count <N>`: Target exact rows per group.
- `--parallel-row-groups <N>`: Row groups encoded at the same time and held in memory (Default: `8`).
- `--compression <STRATEGY>`: `lightweight` (default), `optimal`, or specific codecs.
- `--candidates <LIST>`: The encoding candidates to choose from (Default: all seven).
- `--optimizer <STRATEGY>`: `brute-force` (default) minimizes column chunk size. `threshold` skips compression unless space savings exceed a user-defined percentage.
- `--full-report-path <PATH>`: Exports a CSV detailing the decision process for every column.

For full options: `cargo run --release -- --help`

### Detailed Configuration Strategies

#### How to optimize Row Groups?

Larger chunks reduce metadata overhead. Options are mutually exclusive:

* `--row-group-precise-row-count <N>` **(Recommended)**: Forces exactly N rows per group.
* `--row-group-size <SIZE>`: Sets approximate target size (e.g., `1G`, `256M`).
* `--row-group-count <N>`: Splits file into N equal parts.

#### How to select Encodings?

Every column chunk is written as each candidate, and the smallest one is kept. A candidate sets the data pages, the dictionary and the encoding together:

| Candidate | Pages | Dictionary | Encoding |
|-----------|-------|------------|----------|
| `plain`   | V2    | off        | `PLAIN` |
| `v1`      | V1    | up to 1 MiB | `PLAIN` once the dictionary is full |
| `v2`      | V2    | up to 1 MiB | then `DELTA_BINARY_PACKED` (INT32, INT64), `DELTA_BYTE_ARRAY` (BYTE_ARRAY, FIXED_LEN_BYTE_ARRAY), `RLE` (BOOLEAN) |
| `v2alp`   | V2    | up to 1 MiB | as `v2`, `ALP` for FLOAT and DOUBLE |
| `enc1`    | V2    | off        | `DELTA_BINARY_PACKED` (INT32, INT64), `ALP` (FLOAT, DOUBLE), `DELTA_LENGTH_BYTE_ARRAY` (BYTE_ARRAY), `DELTA_BYTE_ARRAY` (FIXED_LEN_BYTE_ARRAY), `RLE` (BOOLEAN) |
| `enc2`    | V2    | off        | `BYTE_STREAM_SPLIT` (INT32, INT64, FLOAT, DOUBLE, FIXED_LEN_BYTE_ARRAY), `DELTA_BYTE_ARRAY` (BYTE_ARRAY) |
| `dictbig` | V2    | up to 1 GiB | as `v2alp` |

- `--select chunk`: **(Default)** Chooses for each column chunk. `--select column` chooses one candidate for each column of the file, the one with the smallest total; it reads the file twice.
- `--sample-row-groups <K>`: Chooses for each column from K row groups spread over the file instead of all of them. The other row groups are written once, as the chosen candidate.
- `--candidates plain,v1,v2`: Chooses among the listed candidates only. Of two candidates with the same size, the one listed first is kept.
- `ALP` and `BYTE_STREAM_SPLIT` on integers are recent additions to Parquet. Leave out `v2alp`, `enc1`, `enc2` and `dictbig` if your reader does not know them.

#### How to choose the best Compression?

Benchmarks multiple codecs per column to find the local optimum.

- `--compression lightweight`: **(Default)** Tests `uncompressed` and `snappy`.
- `--compression optimal`: Brute-force tests *all* supported algorithms (`zstd`, `lz4`, `gzip`, `brotli`).
- **Custom List:** e.g., `--compression "uncompressed,zstd(3)"` allows you to target specific algorithms.

