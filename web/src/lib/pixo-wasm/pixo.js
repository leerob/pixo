/* @ts-self-types="./pixo.d.ts" */

/**
 * Get the number of bytes per pixel for a color type.
 *
 * * 0 (Gray) = 1 byte
 * * 1 (GrayAlpha) = 2 bytes
 * * 2 (Rgb) = 3 bytes
 * * 3 (Rgba) = 4 bytes
 * @param {number} color_type
 * @returns {number}
 */
export function bytesPerPixel(color_type) {
    const ret = wasm.bytesPerPixel(color_type);
    if (ret[2]) {
        throw takeFromExternrefTable0(ret[1]);
    }
    return ret[0];
}

/**
 * Encode raw pixel data as JPEG.
 *
 * # Arguments
 *
 * * `data` - Raw pixel data as Uint8Array (row-major order, RGB only)
 * * `width` - Image width in pixels
 * * `height` - Image height in pixels
 * * `color_type` - Color type: 0=Gray, 2=Rgb (JPEG only supports these)
 * * `quality` - Quality level 1-100 (85 recommended)
 * * `preset` - Optimization preset: 0=fast, 1=balanced, 2=max
 * * `subsampling_420` - If true, use 4:2:0 chroma subsampling (smaller files)
 *
 * # Returns
 *
 * JPEG file bytes as Uint8Array.
 * @param {Uint8Array | number[]} data
 * @param {number} width
 * @param {number} height
 * @param {number} color_type
 * @param {number} quality
 * @param {number} preset
 * @param {boolean} subsampling_420
 * @returns {Uint8Array}
 */
export function encodeJpeg(data, width, height, color_type, quality, preset, subsampling_420) {
    const val2 = +width;
    const val3 = +height;
    const val4 = +color_type;
    const val5 = +quality;
    const val6 = +preset;
    const val7 = +subsampling_420;
    const ptr0 = passArray8ToWasm0(data, wasm.__wbindgen_malloc);
    const len0 = WASM_VECTOR_LEN;
    const ret = wasm.encodeJpeg(ptr0, len0, val2, val3, val4, val5, val6, val7);
    if (ret[3]) {
        throw takeFromExternrefTable0(ret[2]);
    }
    var v8 = getArrayU8FromWasm0(ret[0], ret[1]).slice();
    wasm.__wbindgen_free(ret[0], ret[1] * 1, 1);
    return v8;
}

/**
 * Encode raw pixel data as PNG.
 *
 * # Arguments
 *
 * * `data` - Raw pixel data as Uint8Array (row-major order)
 * * `width` - Image width in pixels
 * * `height` - Image height in pixels
 * * `color_type` - Color type: 0=Gray, 1=GrayAlpha, 2=Rgb, 3=Rgba
 * * `preset` - Optimization preset: 0=fast, 1=balanced, 2=max
 * * `lossy` - If true, enable quantization for smaller files (reduces colors to 256)
 *
 * # Returns
 *
 * PNG file bytes as Uint8Array.
 * @param {Uint8Array | number[]} data
 * @param {number} width
 * @param {number} height
 * @param {number} color_type
 * @param {number} preset
 * @param {boolean} lossy
 * @returns {Uint8Array}
 */
export function encodePng(data, width, height, color_type, preset, lossy) {
    const val2 = +width;
    const val3 = +height;
    const val4 = +color_type;
    const val5 = +preset;
    const val6 = +lossy;
    const ptr0 = passArray8ToWasm0(data, wasm.__wbindgen_malloc);
    const len0 = WASM_VECTOR_LEN;
    const ret = wasm.encodePng(ptr0, len0, val2, val3, val4, val5, val6);
    if (ret[3]) {
        throw takeFromExternrefTable0(ret[2]);
    }
    var v7 = getArrayU8FromWasm0(ret[0], ret[1]).slice();
    wasm.__wbindgen_free(ret[0], ret[1] * 1, 1);
    return v7;
}

/**
 * Resize an image to new dimensions.
 *
 * # Arguments
 *
 * * `data` - Raw pixel data as Uint8Array (row-major order)
 * * `src_width` - Source image width in pixels
 * * `src_height` - Source image height in pixels
 * * `dst_width` - Destination image width in pixels
 * * `dst_height` - Destination image height in pixels
 * * `color_type` - Color type: 0=Gray, 1=GrayAlpha, 2=Rgb, 3=Rgba
 * * `algorithm` - Resize algorithm: 0=Nearest, 1=Bilinear, 2=Lanczos3
 *
 * # Returns
 *
 * Resized pixel data as Uint8Array with the same color type.
 * @param {Uint8Array | number[]} data
 * @param {number} src_width
 * @param {number} src_height
 * @param {number} dst_width
 * @param {number} dst_height
 * @param {number} color_type
 * @param {number} algorithm
 * @returns {Uint8Array}
 */
export function resizeImage(data, src_width, src_height, dst_width, dst_height, color_type, algorithm) {
    const val2 = +src_width;
    const val3 = +src_height;
    const val4 = +dst_width;
    const val5 = +dst_height;
    const val6 = +color_type;
    const val7 = +algorithm;
    const ptr0 = passArray8ToWasm0(data, wasm.__wbindgen_malloc);
    const len0 = WASM_VECTOR_LEN;
    const ret = wasm.resizeImage(ptr0, len0, val2, val3, val4, val5, val6, val7);
    if (ret[3]) {
        throw takeFromExternrefTable0(ret[2]);
    }
    var v8 = getArrayU8FromWasm0(ret[0], ret[1]).slice();
    wasm.__wbindgen_free(ret[0], ret[1] * 1, 1);
    return v8;
}
function __wbg_get_imports() {
    const import0 = {
        __proto__: null,
        __wbg_Error_208446807d0d1e30: function(arg0, arg1) {
            const ret = Error(getStringFromWasm0(arg0, arg1));
            return ret;
        },
        __wbindgen_init_externref_table: function() {
            const table = wasm.__wbindgen_externrefs;
            table.set(0, undefined);
            table.set(1024, undefined);
            table.set(1025, null);
            table.set(1026, true);
            table.set(1027, false);
        },
    };
    return {
        __proto__: null,
        "./pixo_bg.js": import0,
    };
}

function getArrayU8FromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return getUint8ArrayMemory0().subarray(ptr / 1, ptr / 1 + len);
}

function getStringFromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return decodeText(getUint8ArrayMemory0().subarray(ptr, ptr + len));
}

let cachedUint8ArrayMemory0 = null;
function getUint8ArrayMemory0() {
    if (cachedUint8ArrayMemory0 === null || cachedUint8ArrayMemory0.byteLength === 0) {
        cachedUint8ArrayMemory0 = new Uint8Array(wasm.memory.buffer);
    }
    return cachedUint8ArrayMemory0;
}

function passArray8ToWasm0(arg, malloc) {
    const ptr = malloc(arg.length * 1, 1) >>> 0;
    getUint8ArrayMemory0().set(arg, ptr / 1);
    WASM_VECTOR_LEN = arg.length;
    return ptr;
}

function takeFromExternrefTable0(idx) {
    const value = wasm.__wbindgen_externrefs.get(idx);
    wasm.__externref_table_dealloc(idx);
    return value;
}

let cachedTextDecoder = new TextDecoder('utf-8', { ignoreBOM: true });
cachedTextDecoder.decode();
const MAX_SAFARI_DECODE_BYTES = 2146435072;
let numBytesDecoded = 0;
function decodeText(bytes) {
    numBytesDecoded += bytes.length;
    if (numBytesDecoded >= MAX_SAFARI_DECODE_BYTES) {
        cachedTextDecoder = new TextDecoder('utf-8', { ignoreBOM: true });
        cachedTextDecoder.decode();
        numBytesDecoded = bytes.length;
    }
    return cachedTextDecoder.decode(bytes);
}

let WASM_VECTOR_LEN = 0;

let wasmModule, wasmInstance, wasm;
function __wbg_finalize_init(instance, module) {
    wasmInstance = instance;
    wasm = instance.exports;
    wasmModule = module;
    cachedUint8ArrayMemory0 = null;
    wasm.__wbindgen_start();
    return wasm;
}

async function __wbg_load(module, imports) {
    if (typeof Response === 'function' && module instanceof Response) {
        if (!module.ok) {
            throw new Error(`failed to fetch Wasm: ${module.status} ${module.statusText} fetching '${module.url}'`);
        }

        if (typeof WebAssembly.instantiateStreaming === 'function') {
            try {
                return await WebAssembly.instantiateStreaming(module, imports);
            } catch (e) {
                const validResponse = expectedResponseType(module.type);

                if (validResponse && module.headers.get('Content-Type') !== 'application/wasm') {
                    console.warn("`WebAssembly.instantiateStreaming` failed because your server does not serve Wasm with `application/wasm` MIME type. Falling back to `WebAssembly.instantiate` which is slower. Original error:\n", e);

                } else { throw e; }
            }
        }

        const bytes = await module.arrayBuffer();
        return await WebAssembly.instantiate(bytes, imports);
    } else {
        const instance = await WebAssembly.instantiate(module, imports);

        if (instance instanceof WebAssembly.Instance) {
            return { instance, module };
        } else {
            return instance;
        }
    }

    function expectedResponseType(type) {
        switch (type) {
            case 'basic': case 'cors': case 'default': return true;
        }
        return false;
    }
}

function initSync(module) {
    if (wasm !== undefined) return wasm;


    if (module !== undefined) {
        if (Object.getPrototypeOf(module) === Object.prototype) {
            ({module} = module)
        } else {
            console.warn('using deprecated parameters for `initSync()`; pass a single object instead')
        }
    }

    const imports = __wbg_get_imports();
    if (!(module instanceof WebAssembly.Module)) {
        module = new WebAssembly.Module(module);
    }
    const instance = new WebAssembly.Instance(module, imports);
    return __wbg_finalize_init(instance, module);
}

let __wbg_init_promise;
async function __wbg_init(module_or_path) {
    if (wasm !== undefined) return wasm;
    if (__wbg_init_promise === undefined) {
        __wbg_init_promise = __wbg_init_once(module_or_path);
        __wbg_init_promise.catch(() => { __wbg_init_promise = undefined; });
    }
    return __wbg_init_promise;
}

async function __wbg_init_once(module_or_path) {

    if (module_or_path !== undefined) {
        if (Object.getPrototypeOf(module_or_path) === Object.prototype) {
            ({module_or_path} = module_or_path)
        } else {
            console.warn('using deprecated parameters for the initialization function; pass a single object instead')
        }
    }

    if (module_or_path === undefined) {
        module_or_path = new URL('pixo_bg.wasm', import.meta.url);
    }
    const imports = __wbg_get_imports();

    if (typeof module_or_path === 'string' || (typeof Request === 'function' && module_or_path instanceof Request) || (typeof URL === 'function' && module_or_path instanceof URL)) {
        module_or_path = fetch(module_or_path);
    }

    const { instance, module } = await __wbg_load(await module_or_path, imports);

    return __wbg_finalize_init(instance, module);
}

export { initSync, __wbg_init as default };
