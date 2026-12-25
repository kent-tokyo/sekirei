#!/bin/sh
# A scripted USI engine for the sekirei-mcp tests. The `Mode` option selects how
# it answers `go`.
mode=normal
games=0
while IFS= read -r line; do
    case "$line" in
    usi)
        echo "id name Fake 1"
        echo "id author test"
        echo "option name Mode type string default normal"
        echo "usiok"
        ;;
    "setoption name Mode value "*) mode=${line##* } ;;
    isready)
        echo "info string loading"
        echo "readyok"
        ;;
    usinewgame) games=$((games + 1)) ;;
    "go mate "*)
        case "$mode" in
        nomate) echo "checkmate nomate" ;;
        timeout) echo "checkmate timeout" ;;
        unsupported) echo "checkmate notimplemented" ;;
        silent | deaf) ;;
        crash) exit 1 ;;
        *) echo "checkmate G*5b" ;;
        esac
        ;;
    "go "*)
        echo "info depth 1 multipv 2 score cp -3 pv 2g2f"
        echo "info depth 1 multipv 1 score cp 5 pv 2g2f"
        echo "info depth 2 multipv 1 score cp 7 seldepth 3 nodes $games nps 9 time 1 pv 7g7f 3c3d"
        case "$mode" in
        silent | deaf) ;;
        crash) exit 1 ;;
        *) echo "bestmove 7g7f ponder 3c3d" ;;
        esac
        ;;
    stop)
        [ "$mode" = deaf ] && continue
        echo "bestmove 7g7f"
        echo "checkmate timeout"
        ;;
    quit) exit 0 ;;
    esac
done
