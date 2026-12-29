import { Trash2 } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Sheet, SheetContent, SheetDescription, SheetHeader, SheetTitle } from "@/components/ui/sheet";
import { MAX_HISTORY, type StoredGame } from "@/lib/history";
import { handicapOf } from "@/shogi/handicap";

interface Props {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  games: StoredGame[];
  onOpenGame: (game: StoredGame) => void;
  onRemove: (id: number) => void;
}

const date = new Intl.DateTimeFormat("ja-JP", { month: "numeric", day: "numeric", hour: "2-digit", minute: "2-digit" });

function summary(game: StoredGame) {
  const opponent = game.engineSide === "none" ? "自由対局" : `コンピュータ${game.engineSide === "b" ? "先手" : "後手"}`;
  const result = game.resigned ? `・${game.resigned.reason}` : "";
  return `${handicapOf(game.sfen) ?? "指定局面"}・${opponent}・${game.moves.length}手${result}`;
}

export function HistorySheet({ open, onOpenChange, games, onOpenGame, onRemove }: Props) {
  return (
    <Sheet open={open} onOpenChange={onOpenChange}>
      <SheetContent>
        <SheetHeader>
          <SheetTitle>対局の履歴</SheetTitle>
          <SheetDescription>置き換わった対局を、このブラウザに{MAX_HISTORY}件まで残します。</SheetDescription>
        </SheetHeader>
        <ol className="flex flex-col gap-2 overflow-y-auto px-4 pb-4">
          {games.length === 0 && <li className="text-muted-foreground text-sm">まだありません。</li>}
          {games.map((game) => (
            <li key={game.id} className="flex items-center gap-2 rounded-md border p-2">
              <button
                type="button"
                className="hover:bg-muted min-w-0 flex-1 rounded p-1 text-left text-sm"
                onClick={() => {
                  onOpenGame(game);
                  onOpenChange(false);
                }}
              >
                <span className="text-muted-foreground block text-xs">{date.format(game.id)}</span>
                {summary(game)}
              </button>
              <Button variant="ghost" size="icon" aria-label="この履歴を削除" onClick={() => onRemove(game.id)}>
                <Trash2 />
              </Button>
            </li>
          ))}
        </ol>
      </SheetContent>
    </Sheet>
  );
}
