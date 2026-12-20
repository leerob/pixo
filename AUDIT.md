# Pixo audit

**Baseline** [437bf63](https://github.com/leerob/pixo/commit/437bf63ec0236902947761e7bc5bc9fe79c484f3) · **Reviewed** December 2026

## Results

Decoding the 2864×1912 playground PNG fell from 5.79 seconds to 49.8 ms
on Apple Silicon. The decoded bytes match an independent decoder. Balanced
PNG and JPEG encoding on the rocket fixture improved 2.28× and 8.28×,
respectively. On a repetitive grayscale image, maximum compression used
17.5 MiB peak RSS, down from 344 MiB, with identical output. The
[measurement report](benches/BENCHMARKS.md) includes every timed workload,
the build settings and reproduction commands.

The largest gains come from eliminating repeated work. The DEFLATE decoder
precomputes code ranges and reuses fixed tables. PNG quantization fills
only the color buckets an image uses. The optimal LZ77 parser stores
runs of distances and bounds its working set by processing large streams
in 1 MiB blocks. Concurrent deflaters no longer share a lock for the
duration of a compression job.

## Findings and fixes

| Area | Finding | Change and evidence |
|---|---|---|
| Native input handling | Size checks could occur after expansion or allocation. | Bound reads, pixel counts, inflated scanlines, JPEG planes and resize buffers. Check every DEFLATE literal, stored block and match before growing output. Test over-limit data and narrow transposed images. |
| PNG | Invalid chunk ordering, palette indices and compressed streams could be accepted. Color keys and packed grayscale could change pixel values. | Validate critical chunks, color/depth combinations, palette references, checksums and Huffman trees. Match transparency keys before reducing precision. Check packed and 16-bit examples and compare all pixels on the three benchmark PNGs. |
| JPEG decoding | Truncated scans could yield partial images. Restart handling and odd-frequency scaling could produce wrong pixels. | Validate marker lengths, table references, sampling and restart sequence. Require complete entropy data. Check the integer transform against cosine bases and grayscale output against a separate decoder within one level. |
| JPEG encoding | Progressive 4:2:0 could reorder blocks. Frequency counts and emitted symbols could diverge, and optimized codes wasted bits. | Share quantized coefficients across counting and writing, handle padding by scan type and reserve a padding code. Independent decoding yields the same pixels across grayscale, 4:4:4, 4:2:0, optimized and progressive variants with restart intervals. |
| Color and resizing | Transparent RGB could be lost in lossless presets. Periodic sampling and sorted ties biased palettes. Singleton bilinear output sampled a corner. | Preserve hidden colors by default, sample across intervals, spread frequency ties across the color space and center singleton axes. Same-size resize copies pixels directly. |
| SIMD | Some safe wrappers passed inconsistent lengths to vector routines. Scalar builds still compiled architecture-specific unsafe DCT code. Several x86 checks were disabled. | Bound matches, require equal filter rows, gate dispatch, share the corrected integer DCT, carry incoming Adler sums through SSSE3 blocks and reduce folded CRC bytes with the PNG table. Re-enable equality tests. |
| CLI and browser | Stdin sizes and escaped paths could produce incorrect reports. Work could outlive cancellation, and ZIP entries could overwrite each other. | Check JSON escaping and binary stdout separation. Serialize worker requests, cancel stale jobs, close bitmaps and assign unique archive names. Verify actual ZIP entries and resize dimensions in Chromium. |
| Build and dependencies | Outdated lockfiles, independent WASM build commands and broad CI defaults increased maintenance risk. | Refresh both lockfiles, narrow codec test dependencies, use read-only workflow permissions, disable persisted checkout credentials and share the locked WASM build script between local and CI builds. |

## Dependency checks

| Check | Baseline | Updated |
|---|---:|---:|
| cargo-audit 0.23.0, RustSec database c5d0516 | 12 vulnerabilities, 10 warnings | 0 vulnerabilities, 0 warnings |
| pnpm audit, web lockfile | 61 findings, including 20 high and 1 critical | 0 findings |

Both comparisons include development dependencies. A lockfile match does
not establish reachability in a deployed application. These checks cover
published advisories available at review time. They cannot establish
the absence of other defects.

## Compatibility and tradeoffs

- The native decoder and CLI accept up to 256 MiB of input and 67,108,864
  pixels. PNG filtered scanlines and JPEG sample planes each have a
  256 MiB limit. Strict parsing rejects damaged images that used to yield
  partial output. See [decoder support](docs/decoding.md).
- Resize output and the Lanczos intermediate each have a 256 MiB limit.
  The sum of source and destination dimensions for Lanczos is capped at
  2,097,152. JPEG paths retaining coefficients cap them at 512 MiB.
  These are per-buffer limits. Applications processing untrusted batches
  still need process-level resource limits.
- The browser caps each input file at 64 MiB, each side at 16,384 pixels,
  each image at 33,554,432 pixels and the batch at 67,108,864 pixels.
  Browser bitmap decoding precedes the dimension check.
- Lossless PNG preserves hidden RGB unless alpha optimization is requested.
  Corrected quantization can increase file size. The 128×128 forced-palette
  sample grew 25.5%. JPEG pixel values can change after correcting the
  inverse transform. Multi-block compression can change output size.
- Native release builds favor speed over binary size. The local CLI grew
  from about 671 KiB to 927 KiB. The separate size-oriented WASM release
  went from 166,864 to 158,862 bytes. The Rust source requires 1.88 or
  later for slice APIs. Testing used 1.100.1. The frontend now uses
  SvelteKit 3 and Vite 8. See [web setup](web/README.md).

## Verification and limits

- On macOS arm64, Cargo reported 931 passing tests with all features and
  681 without default features. The runs overlap. Respectively 107 and 106
  documentation examples remained ignored. Four optional checks that
  depend on external Kodak, PNGSuite and JPEG corpora can return early when
  offline. Those corpora were unavailable. The checked-in fixtures and
  [new regression tests](tests/invariants.rs) ran locally.
- Formatting, Clippy with warnings denied, rustdoc, the WASM build,
  Svelte checks and the production frontend build passed. Chromium ran
  all 32 browser tests with retries disabled. The final WASM benchmark
  compared every output byte with the original build.
- The x86_64 library passed cross-target Clippy and its SIMD unit tests
  were type-checked. A scalar model of the vector CRC steps reproduced
  the old mismatch and verified the new reduction against zlib. Native
  x86 execution, hosted CI, Safari, Firefox and deployment were outside
  this local run. The CI Linux job exercises the restored x86 tests.
- No extended fuzzing campaign or external penetration test was performed.
  The native decoder supports non-interlaced PNG and single-scan baseline
  JPEG. Progressive JPEG output was checked with a separate decoder.

The format checks follow [PNG](https://www.w3.org/TR/png-3/),
[DEFLATE](https://www.rfc-editor.org/rfc/rfc1951) and
[JPEG T.81](https://www.itu.int/rec/T-REC-T.81-199209-I/en).
