import { CartesianGrid, Line, LineChart, ReferenceLine, XAxis, YAxis } from "recharts";
import { ChartContainer, ChartTooltip, ChartTooltipContent } from "@/components/ui/chart";

interface Props {
  data: { ply: number; score: number | null }[];
  cursor: number;
  onSelect: (ply: number) => void;
}

/** Loaded on demand: the chart library is half of the application's size. */
export default function EvalChart({ data, cursor, onSelect }: Props) {
  return (
    <ChartContainer config={{ score: { label: "評価値", color: "#ea580c" } }} className="h-40 w-full">
      <LineChart
        data={data}
        margin={{ left: 0, right: 8, top: 8 }}
        onClick={(e) => e?.activeLabel !== undefined && onSelect(Number(e.activeLabel))}
      >
        <CartesianGrid vertical={false} />
        <XAxis dataKey="ply" type="number" domain={[0, "dataMax"]} allowDecimals={false} />
        <YAxis domain={[-3000, 3000]} width={44} />
        <ReferenceLine y={0} stroke="var(--muted-foreground)" />
        <ReferenceLine x={cursor} stroke="var(--muted-foreground)" strokeDasharray="3 3" />
        <ChartTooltip content={<ChartTooltipContent hideLabel />} />
        <Line dataKey="score" stroke="var(--color-score)" strokeWidth={2.5} dot={{ r: 2 }} connectNulls isAnimationActive={false} />
      </LineChart>
    </ChartContainer>
  );
}
