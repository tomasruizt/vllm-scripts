#!/bin/bash
# Compares the server logs of a run with expectations.tsv. Usage: check.sh <run_id>
# Prints one markdown table row per expectation and writes the JSON lines next to the logs.
set -uo pipefail
cd "$(dirname "$0")"
RUN=results/$1
MARKER='Resolved config after model load: '

main() {
    echo "| config | expectation | result |"
    echo "|---|---|---|"
    for log in "$RUN"/c*.log; do
        check_config "$(basename "$log" .log)"
    done
}

check_config() {
    local name=$1 log=$RUN/$1.log json=$RUN/$1.json
    grep -o "$MARKER.*" "$log" | sed 's/^[^{]*//' > "$json"
    row "$name" "exactly one line in the server log" "$(count "$MARKER" "$log")" 1
    row "$name" "the server started" "$(count 'Application startup complete' "$log" | sed 's/^[1-9].*/started/')" started
    row "$name" "no 'Could not' warning from the new code" "$(count 'Could not \(log the resolved\|collect the backends\)' "$log")" 0
    row "$name" "backends equal the 'Backends selected' table" "$(backends_match_table "$name")" true
    awk -F'\t' -v name="$name" '$1 == "all" || $1 == name' expectations.tsv | while IFS=$'\t' read -r _ what expr; do
        row "$name" "$what" "$(jq -r "$expr" "$json" 2>&1 | tail -1)" true
    done
}

count() { grep -c "$1" "$2"; }

row() {
    local result="PASS"
    [ "$3" = "$4" ] || result="**FAIL** (got \`$3\`)"
    echo "| $1 | $2 | $result |"
}

# Every (kind, n_layers, backend) of the JSON line must be a row of a table in the same log.
backends_match_table() {
    local log=$RUN/$1.log json=$RUN/$1.json
    local table_rows
    table_rows=$(sed -E 's/^.*\[utils\.py:[0-9]+\] //' "$log" | awk -F'|' 'NF == 4 { split($3, backend, " "); gsub(/ /, "", $1); gsub(/ /, "", $2); print $1, $2, backend[1] }')
    jq -r '.backends[][] | "\(.kind) \(.n_layers) \(.backend)"' "$json" | while read -r row; do
        grep -qxF "$row" <<< "$table_rows" || echo "missing: $row"
    done | grep -q missing && echo false || echo true
}

main
