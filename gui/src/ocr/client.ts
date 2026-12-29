import type { OcrRequest, OcrResponse, OcrResult } from "./worker";

/** Larger images are scaled down; text stays readable at this size. */
const MAX_PIXELS = 4_000_000;

async function pixels(file: Blob): Promise<OcrRequest> {
  const image = await createImageBitmap(file);
  const scale = Math.min(1, Math.sqrt(MAX_PIXELS / (image.width * image.height)));
  const width = Math.max(1, Math.round(image.width * scale));
  const height = Math.max(1, Math.round(image.height * scale));
  const context = new OffscreenCanvas(width, height).getContext("2d")!;
  context.drawImage(image, 0, 0, width, height);
  image.close();
  return { rgba: context.getImageData(0, 0, width, height).data, width, height };
}

/** Read the moves of a kifu image. The image never leaves the browser. */
export async function readKifuImage(file: Blob): Promise<OcrResult> {
  const request = await pixels(file);
  // A fresh worker per image: it is loaded only when used and freed afterwards.
  const worker = new Worker(new URL("./worker.ts", import.meta.url), { type: "module" });
  try {
    return await new Promise((resolve, reject) => {
      worker.onmessage = ({ data }: MessageEvent<OcrResponse>) =>
        data.ok ? resolve(data.result) : reject(new Error(data.error));
      worker.onerror = () => reject(new Error("画像の読み取りを開始できませんでした"));
      worker.postMessage(request, [request.rgba.buffer]);
    });
  } finally {
    worker.terminate();
  }
}
