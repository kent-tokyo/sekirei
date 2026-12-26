import init from "sekirei-wasm";
import { handlers } from "./handlers";
import type { RequestType } from "./protocol";

const ready = init();

self.onmessage = async (event: MessageEvent<{ id: number; type: RequestType; args: never }>) => {
  const { id, type, args } = event.data;
  try {
    await ready;
    self.postMessage({ id, ok: true, value: handlers[type](args) });
  } catch (error) {
    const message = (error as { message?: string }).message ?? String(error);
    self.postMessage({ id, ok: false, error: message });
  }
};
