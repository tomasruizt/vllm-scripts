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
    row "$name" "no 'Could not' warning from the new code" "$(count 'Could not log the resolved' "$log")" 0
    row "$name" "strict JSON (no Infinity or NaN)" "$(is_strict_json "$json")" true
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

is_strict_json() {
    ~/.venv/bin/python -c 'import json, sys
def reject(c): raise ValueError(c)
json.loads(open(sys.argv[1]).read(), parse_constant=reject)
print("true")' "$1" 2>/dev/null || echo false
}

main
