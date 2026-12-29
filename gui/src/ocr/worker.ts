/// <reference lib="webworker" />
import init, { readKifu } from "./pkg/sekirei_ocr";

export interface OcrRequest {
  rgba: Uint8ClampedArray;
  width: number;
  height: number;
}

export interface OcrResult {
  kif: string;
  /** Numbers of the moves to check against the image. */
  doubtful: number[];
  stoppedAt?: string;
}

export type OcrResponse = { ok: true; result: OcrResult } | { ok: false; error: string };

self.onmessage = async ({ data }: MessageEvent<OcrRequest>) => {
  try {
    await init();
    const reading = readKifu(new Uint8Array(data.rgba.buffer), data.width, data.height);
    const result = { kif: reading.kif, doubtful: Array.from(reading.doubtful), stoppedAt: reading.stoppedAt };
    reading.free();
    self.postMessage({ ok: true, result } satisfies OcrResponse);
  } catch (error) {
    self.postMessage({ ok: false, error: error instanceof Error ? error.message : String(error) } satisfies OcrResponse);
  }
};
