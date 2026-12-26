import type { Requests, RequestType } from "./protocol";

/** One Web Worker holding one wasm instance. Requests run in order. */
export class Engine {
  private worker = new Worker(new URL("./worker.ts", import.meta.url), { type: "module" });
  private pending = new Map<number, { resolve: (v: never) => void; reject: (e: Error) => void }>();
  private nextId = 0;

  constructor() {
    this.worker.onmessage = (event) => {
      const { id, ok, value, error } = event.data;
      const request = this.pending.get(id);
      this.pending.delete(id);
      if (ok) request?.resolve(value as never);
      else request?.reject(new Error(error));
    };
    this.worker.onerror = () => this.fail(new Error("エンジンを起動できませんでした"));
  }

  call<K extends RequestType>(type: K, args: Requests[K][0]): Promise<Requests[K][1]> {
    return new Promise((resolve, reject) => {
      const id = this.nextId++;
      this.pending.set(id, { resolve, reject });
      this.worker.postMessage({ id, type, args });
    });
  }

  private fail(error: Error) {
    for (const request of this.pending.values()) request.reject(error);
    this.pending.clear();
  }

  /** Unanswered requests are dropped, not rejected: their caller is gone. */
  terminate() {
    this.worker.terminate();
    this.pending.clear();
  }
}
