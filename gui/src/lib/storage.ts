// Everything stays in this browser: settings and the current game in
// localStorage, the (large) NNUE file in IndexedDB.

export function loadJson<T>(key: string, fallback: T): T {
  try {
    const value = localStorage.getItem(`sekirei.${key}`);
    return value === null ? fallback : (JSON.parse(value) as T);
  } catch {
    return fallback;
  }
}

export function saveJson(key: string, value: unknown) {
  try {
    localStorage.setItem(`sekirei.${key}`, JSON.stringify(value));
  } catch {
    // Storage full or disabled: the app still works, it just forgets.
  }
}

export interface StoredNetwork {
  name: string;
  bytes: Uint8Array;
}

function request<T>(mode: IDBTransactionMode, run: (store: IDBObjectStore) => IDBRequest<T>): Promise<T> {
  return new Promise((resolve, reject) => {
    const open = indexedDB.open("sekirei", 1);
    open.onupgradeneeded = () => open.result.createObjectStore("files");
    open.onerror = () => reject(open.error);
    open.onsuccess = () => {
      const db = open.result;
      const transaction = db.transaction("files", mode);
      const result = run(transaction.objectStore("files"));
      transaction.oncomplete = () => (db.close(), resolve(result.result));
      transaction.onabort = () => (db.close(), reject(transaction.error));
    };
  });
}

export const loadNetworkFile = () =>
  request<StoredNetwork | undefined>("readonly", (store) => store.get("network"));
export const saveNetworkFile = (network: StoredNetwork) =>
  request("readwrite", (store) => store.put(network, "network"));
export const clearNetworkFile = () => request("readwrite", (store) => store.delete("network"));
