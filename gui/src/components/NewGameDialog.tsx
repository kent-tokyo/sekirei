import { useState, type ReactNode } from "react";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Label } from "@/components/ui/label";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { TIME_CONTROLS, type TimeControl } from "@/shogi/clock";
import { HANDICAPS, handicapOf, type Handicap } from "@/shogi/handicap";
import { LEVELS, type EngineSide, type Game, type Level, type NewGame } from "@/useGame";

interface Props {
  game: Game;
  open: boolean;
  onOpenChange: (open: boolean) => void;
  onStart: (options: NewGame) => void;
}

function Field({ label, value, onChange, items }: { label: string; value: string; onChange: (v: string) => void; items: [string, ReactNode][] }) {
  return (
    <div className="flex flex-col gap-1">
      <Label htmlFor={label}>{label}</Label>
      <Select value={value} onValueChange={onChange}>
        <SelectTrigger id={label} className="w-full">
          <SelectValue />
        </SelectTrigger>
        <SelectContent>
          {items.map(([key, text]) => (
            <SelectItem key={key} value={key}>
              {text}
            </SelectItem>
          ))}
        </SelectContent>
      </Select>
    </div>
  );
}

function Form({ game, onStart, close }: { game: Game; onStart: Props["onStart"]; close: () => void }) {
  const [side, setSide] = useState<EngineSide>(game.engineSide);
  const [level, setLevel] = useState<Level>(game.level);
  const [handicap, setHandicap] = useState<Handicap>(() => handicapOf(game.plies[0]?.sfen ?? "") ?? "平手");
  const [time, setTime] = useState<TimeControl>(game.clock?.control ?? "none");
  const even = handicap === "平手";

  return (
    <>
      <Field
        label="コンピュータ"
        value={side}
        onChange={(v) => setSide(v as EngineSide)}
        items={[
          ["w", even ? "後手を持つ" : "上手（駒を落とす側）"],
          ["b", even ? "先手を持つ" : "下手"],
          ["none", "指さない（自分で両方指す）"],
        ]}
      />
      <Field label="強さ" value={level} onChange={(v) => setLevel(v as Level)} items={Object.entries(LEVELS).map(([key, { label }]) => [key, label])} />
      <Field label="手合割" value={handicap} onChange={(v) => setHandicap(v as Handicap)} items={Object.keys(HANDICAPS).map((name) => [name, name])} />
      <Field label="持ち時間" value={time} onChange={(v) => setTime(v as TimeControl)} items={Object.entries(TIME_CONTROLS).map(([key, { label }]) => [key, label])} />
      <DialogFooter>
        <Button
          variant="outline"
          onClick={() => {
            game.setEngineSide(side);
            game.setLevel(level);
            close();
          }}
        >
          この局面から続ける
        </Button>
        <Button
          onClick={() => {
            onStart({ side, level, handicap, time });
            close();
          }}
        >
          対局開始
        </Button>
      </DialogFooter>
    </>
  );
}

export function NewGameDialog({ game, open, onOpenChange, onStart }: Props) {
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="sm:max-w-sm" aria-describedby={undefined}>
        <DialogHeader>
          <DialogTitle>対局の設定</DialogTitle>
        </DialogHeader>
        {/* Mounted per opening, so it starts from the current settings. */}
        <Form game={game} onStart={onStart} close={() => onOpenChange(false)} />
      </DialogContent>
    </Dialog>
  );
}
