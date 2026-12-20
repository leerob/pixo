# WebAssembly (WASM)

Use pixo in browser and Node.js applications via WebAssembly.

## API

The WASM build exposes four image functions.

```typescript
encodePng(data: Uint8Array, width: number, height: number, colorType: number, preset: number, lossy: boolean): Uint8Array
encodeJpeg(data: Uint8Array, width: number, height: number, colorType: number, quality: number, preset: number, subsampling420: boolean): Uint8Array
bytesPerPixel(colorType: number): number
resizeImage(data: Uint8Array, srcWidth: number, srcHeight: number, dstWidth: number, dstHeight: number, colorType: number, algorithm: number): Uint8Array
```

## Building

Run these commands from the repository root with Node.js and Rust installed.
The binding generator version must match `Cargo.lock`. Add Binaryen 132
(`wasm-opt`) to your PATH for the same size optimizations as CI.

```bash
rustup target add wasm32-unknown-unknown
cargo install --locked wasm-bindgen-cli --version 0.2.130
node web/scripts/build-wasm.mjs
```

The script builds the library with `--locked --profile wasm-release
--no-default-features --features wasm,simd`. This profile retains the metadata
needed by wasm-bindgen and optimizes for size. It prefers rustup-managed
tools when both Homebrew and rustup are installed. The generated bindings
and optimized binary live in `web/src/lib/pixo-wasm`.

See the [benchmark report](../benches/BENCHMARKS.md) for measured size and timings.
