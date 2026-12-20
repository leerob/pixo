import type { CompressOptions, ResizeOptions } from "./wasm";

export type Work =
  | { type: "init" }
  | { type: "compress"; image: ImageData; options: CompressOptions; resize?: ResizeOptions };

export type Output = {
  blob: Blob;
  elapsedMs: number;
  width: number;
  height: number;
};

let worker: Worker | undefined;
let queue = Promise.resolve();

// Keep queued requests as references. Only clone the active image, and start
// the timeout when dispatching, so large batches don't time out in the queue.
function dispatch(work: Work, signal?: AbortSignal): Promise<Output | undefined> {
  return new Promise((resolve, reject) => {
    signal?.throwIfAborted();
    const current = worker ??= new Worker(new URL("./compress.worker.ts", import.meta.url), {
      type: "module",
    });
    const timer = setTimeout(() => fail(new Error("Compression timed out")), 120000);
    const cancel = () => fail(new DOMException("Cancelled", "AbortError"));

    function cleanup() {
      clearTimeout(timer);
      signal?.removeEventListener("abort", cancel);
      current.onmessage = current.onerror = current.onmessageerror = null;
    }
    function fail(error: unknown) {
      cleanup();
      // Synchronous WASM cannot receive cancellation messages until it returns.
      current.terminate();
      worker = undefined;
      reject(error);
    }
    signal?.addEventListener("abort", cancel, { once: true });
    current.onerror = () => fail(new Error("Image worker crashed"));
    current.onmessageerror = () => fail(new Error("Invalid worker response"));
    current.onmessage = ({ data }) => {
      if (data.error) return fail(new Error(data.error));
      cleanup();
      resolve(data.result);
    };
    try {
      current.postMessage(work);
    } catch (error) {
      fail(error);
    }
  });
}

function enqueue(work: Work, signal?: AbortSignal) {
  const result = queue.then(() => dispatch(work, signal));
  queue = result.then(() => {}, () => {});
  return result;
}

export function initWorker() {
  return enqueue({ type: "init" });
}

export async function compressImage(
  image: ImageData,
  options: CompressOptions,
  resize: ResizeOptions | undefined,
  signal: AbortSignal,
): Promise<Output> {
  const result = await enqueue({ type: "compress", image, options, resize }, signal);
  if (!result) throw new Error("Missing compression result");
  return result;
}
