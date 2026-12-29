import { FileUp } from "lucide-react";
import { useRef, useState } from "react";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Textarea } from "@/components/ui/textarea";
import { decodeKif } from "@/shogi/kif";

interface Props {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  onImport: (text: string) => Promise<boolean>;
}

export function ImportDialog({ open, onOpenChange, onImport }: Props) {
  const [text, setText] = useState("");
  const file = useRef<HTMLInputElement>(null);

  async function load(value: string) {
    if (await onImport(value)) {
      setText("");
      onOpenChange(false);
    }
  }

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent>
        <DialogHeader>
          <DialogTitle>棋譜を読み込む</DialogTitle>
          <DialogDescription>KIF、SFEN、USI の position コマンドに対応します。</DialogDescription>
        </DialogHeader>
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
          accept=".kif,.kifu,.txt,.sfen"
          aria-label="棋譜ファイル"
          className="hidden"
          onChange={async (e) => {
            const picked = e.target.files?.[0];
            e.target.value = "";
            if (picked) await load(decodeKif(new Uint8Array(await picked.arrayBuffer())));
          }}
        />
        <DialogFooter>
          <Button variant="outline" onClick={() => file.current?.click()}>
            <FileUp /> ファイルを選ぶ
          </Button>
          <Button disabled={!text.trim()} onClick={() => load(text)}>
            読み込む
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
