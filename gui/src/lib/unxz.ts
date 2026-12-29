import { XzReadableStream } from "xz-decompress";

const MAGIC = [0xfd, 0x37, 0x7a, 0x58, 0x5a, 0x00];

export const isXz = (bytes: Uint8Array) => MAGIC.every((value, i) => bytes[i] === value);

/** Returns the bytes unchanged unless they are an .xz archive (as released weights are). */
export async function unxz(bytes: Uint8Array<ArrayBuffer>): Promise<Uint8Array<ArrayBuffer>> {
  if (!isXz(bytes)) return bytes;
  const stream = new XzReadableStream(new Blob([bytes]).stream());
  return new Uint8Array(await new Response(stream).arrayBuffer());
}
