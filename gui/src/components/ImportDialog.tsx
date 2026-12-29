import { FileUp, Loader2 } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Textarea } from "@/components/ui/textarea";
import { readKifuImage } from "@/ocr/client";
import { decodeKif } from "@/shogi/kif";

interface Props {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  onImport: (text: string) => Promise<boolean>;
}

/** An image that was read, kept on screen to compare with the text. */
interface Picture {
  image: Blob;
  notes: string[];
}

/** Draws the picked image; a canvas never turns file contents into markup or URLs. */
function Preview({ image }: { image: Blob }) {
  const canvas = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    let current = true;
    createImageBitmap(image).then(
      (bitmap) => {
        const target = canvas.current;
        if (current && target) {
          target.width = bitmap.width;
          target.height = bitmap.height;
          target.getContext("2d")!.drawImage(bitmap, 0, 0);
        }
        bitmap.close();
      },
      () => {}, // The reader reports an image it cannot open.
    );
    return () => {
      current = false;
    };
  }, [image]);

  return <canvas ref={canvas} role="img" aria-label="読み取った画像" className="mx-auto max-w-full" />;
}

export function ImportDialog({ open, onOpenChange, onImport }: Props) {
  const [text, setText] = useState("");
  const [picture, setPicture] = useState<Picture | null>(null);
  const [reading, setReading] = useState(false);
  const file = useRef<HTMLInputElement>(null);
  /** Only the latest image may fill the dialog. */
  const latest = useRef(0);

  function reset() {
    latest.current++;
    setText("");
    setPicture(null);
    setReading(false);
  }

  async function load(value: string) {
    if (await onImport(value)) {
      reset();
      onOpenChange(false);
    }
  }

  async function read(image: Blob) {
    const request = ++latest.current;
    setPicture({ image, notes: [] });
    setText("");
    setReading(true);
    let kif = "";
    let notes: string[];
    try {
      const result = await readKifuImage(image);
      const found = /^ *1 /m.test(result.kif);
      kif = found ? result.kif : "";
      notes = found
        ? ["内容を画像と見比べて、直してから読み込んでください。"]
        : ["指し手を読み取れませんでした。平手の横書きの棋譜に対応します。"];
      if (result.doubtful.length) notes.push(`確認が必要な手: ${result.doubtful.join("、")} 手目`);
      if (found && result.stoppedAt) notes.push(`「${result.stoppedAt}」を読めず、そこで中断しました。`);
    } catch (error) {
      notes = [error instanceof Error ? error.message : "画像を読み取れませんでした。"];
    }
    if (request !== latest.current) return;
    setText(kif);
    setPicture({ image, notes });
    setReading(false);
  }

  async function pick(picked: File) {
    if (picked.type.startsWith("image/")) await read(picked);
    else await load(decodeKif(new Uint8Array(await picked.arrayBuffer())));
  }

  return (
    <Dialog
      open={open}
      onOpenChange={(next) => {
        if (!next) reset();
        onOpenChange(next);
      }}
    >
      <DialogContent
        className="max-h-[90dvh] overflow-y-auto"
        onPaste={(e) => {
          const image = [...e.clipboardData.files].find((f) => f.type.startsWith("image/"));
          if (!image) return;
          e.preventDefault();
          void read(image);
        }}
      >
        <DialogHeader>
          <DialogTitle>棋譜を読み込む</DialogTitle>
          <DialogDescription>
            KIF、SFEN、USI の position コマンドと、棋譜の画像（貼り付け可）に対応します。画像は外部に送りません。
          </DialogDescription>
        </DialogHeader>
        {picture && (
          <>
            <div className="max-h-48 overflow-auto rounded-md border">
              <Preview image={picture.image} />
            </div>
            <div role="status" className="text-sm text-muted-foreground">
              {reading ? (
                <p className="flex items-center gap-2">
                  <Loader2 className="size-4 animate-spin" /> 読み取り中…
                </p>
              ) : (
                picture.notes.map((note) => <p key={note}>{note}</p>)
              )}
            </div>
          </>
        )}
        <Textarea
          aria-label="読み込む局面"
          placeholder="KIF の貼り付け、または position startpos moves 7g7f …"
          className="max-h-60 min-h-32"
          value={text}
          onChange={(e) => setText(e.target.value)}
        />
        <input
          ref={file}
          type="file"
          accept=".kif,.kifu,.txt,.sfen,image/*"
          aria-label="棋譜ファイル"
          className="hidden"
          onChange={async (e) => {
            const picked = e.target.files?.[0];
            e.target.value = "";
            if (picked) await pick(picked);
          }}
        />
        <DialogFooter>
          <Button variant="outline" onClick={() => file.current?.click()}>
            <FileUp /> ファイル・画像を選ぶ
          </Button>
          <Button disabled={!text.trim() || reading} onClick={() => load(text)}>
            読み込む
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
