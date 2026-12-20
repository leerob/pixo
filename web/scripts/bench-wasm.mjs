// Run from the repository root. Optionally pass an old wrapper (.mjs) and .wasm.
import { readFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';
import assert from 'node:assert/strict';
import * as current from '../src/lib/pixo-wasm/pixo.js';

const [wrapper, binary] = process.argv.slice(2);
const builds = [];
if (wrapper && binary) {
	const previous = await import(pathToFileURL(wrapper).href);
	await previous.default({ module_or_path: readFileSync(binary) });
	builds.push(previous);
}
await current.default({ module_or_path: readFileSync(new URL('../src/lib/pixo-wasm/pixo_bg.wasm', import.meta.url)) });
builds.push(current);

let state = 41;
for (const size of [32, 128, 512]) {
	const pixels = Uint8Array.from({ length: size * size * 3 }, () => {
		state ^= state << 13;
		state ^= state >>> 17;
		state ^= state << 5;
		return state & 255;
	});
	let reference;
	for (const mod of builds) {
		const run = () => mod.encodePng(pixels, size, size, 2, 1, true);
		const warmup = run();
		reference ??= warmup;
		assert.deepEqual(warmup, reference);
		const samples = Array.from({ length: 5 }, () => {
			const start = performance.now();
			const output = run();
			const elapsed = performance.now() - start;
			assert.deepEqual(output, reference);
			return elapsed;
		}).sort((a, b) => a - b);
		console.log(mod === current ? 'current' : 'previous', size, samples[2].toFixed(3), 'ms', reference.length, 'bytes');
	}
}
