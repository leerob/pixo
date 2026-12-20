# pixo web optimizer (SvelteKit + WASM)

Client-side PNG/JPEG compression powered by the `pixo` Rust library compiled to WebAssembly. Select images from disk, tune PNG filters or JPEG quality, and compare originals with a draggable before/after slider—all without leaving the browser.

## Stack

- SvelteKit + TypeScript
- Tailwind CSS
- WebAssembly build of `pixo` (Rust)

## Getting started

```sh
# install deps
pnpm install --frozen-lockfile

# build the WASM bundle from the Rust crate into src/lib/pixo-wasm
pnpm wasm:build

# start the dev server
pnpm dev
```

Then open the printed local URL (default `http://localhost:5173` or the next free port). Drop PNG/JPEG files or use the file picker, adjust options, compress, and use the slider to compare.

## Scripts

- `pnpm wasm:build` — builds the Rust crate for `wasm32-unknown-unknown` and runs `wasm-bindgen` (uses a cached binary from `wasm-pack` if available).
- `pnpm dev` — start the SvelteKit dev server.
- `pnpm check` — SvelteKit type/syntax checks.
- `pnpm build` — production build.
- `pnpm e2e` — after `pnpm build` and `pnpm exec playwright install chromium`, runs Playwright against a local preview.

CI uses Node 24 and pnpm 10.30.3. See the [WASM build instructions](../docs/wasm.md)
for prerequisites. The repository includes the compiled module, so rebuilding
it is only needed when changing Rust code or the toolchain.
