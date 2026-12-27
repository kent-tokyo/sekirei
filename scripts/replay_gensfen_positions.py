#!/usr/bin/env python3
"""Recover USI prefixes and expected SFENs for a split gensfen TSV."""

import argparse
import json
import re
from pathlib import Path

from split_gensfen_by_game import load_records


MOVE = re.compile(r"(?:[1-9][a-i][1-9][a-i]\+?|[PLNSGBR]\*[1-9][a-i])")


def replay(rows_path, sidecars):
    rows, _ = load_records([rows_path])
    wanted = {row.game_id for row in rows}
    histories = {}
    for source in sidecars:
        with source.open(encoding="utf-8") as records:
            for line_number, line in enumerate(records, 1):
                game = json.loads(line)
                game_id = game["source_game_id"]
                if game_id not in wanted:
                    continue
                if game_id in histories:
                    raise ValueError(f"{source}:{line_number}: duplicate history for {game_id}")
                moves = game.get("moves")
                if not isinstance(moves, list) or not all(
                    isinstance(move, str) and MOVE.fullmatch(move) for move in moves
                ):
                    raise ValueError(f"{source}:{line_number}: no valid move history for {game_id}")
                histories[game_id] = moves

    positions = []
    for row in rows:
        if row.game_id not in histories:
            raise ValueError(f"no move history for {row.game_id}")
        moves = histories[row.game_id]
        if row.ply > len(moves):
            raise ValueError(f"ply {row.ply} exceeds the move history for {row.game_id}")
        prefix = "startpos" if row.ply == 0 else "startpos moves " + " ".join(moves[:row.ply])
        positions.append(f"{prefix}\t{row.sfen}\n")
    return positions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rows", type=Path)
    parser.add_argument("--lineage", type=Path, action="append", required=True)
    args = parser.parse_args()
    try:
        positions = replay(args.rows, args.lineage)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"gensfen replay: {error}\n")
    print("".join(positions), end="")


if __name__ == "__main__":
    main()
