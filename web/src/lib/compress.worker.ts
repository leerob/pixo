import type { Work, Output } from "./compress-client";
import { compressImage, initWasm, resizeImage } from "./wasm";

self.onmessage = async ({ data }: MessageEvent<Work>) => {
  try {
    if (data.type === "init") {
      await initWasm();
      self.postMessage({});
      return;
    }
    // Resize and encode in one worker invocation. Only the final blob crosses
    // back to the main thread, even when the source was resized.
    const image = data.resize ? await resizeImage(data.image, data.resize) : data.image;
    const { blob, elapsedMs } = await compressImage(image, data.options);
    const result: Output = { blob, elapsedMs, width: image.width, height: image.height };
    self.postMessage({ result });
  } catch (error) {
    self.postMessage({ error: error instanceof Error ? error.message : "Image processing failed" });
  }
};
