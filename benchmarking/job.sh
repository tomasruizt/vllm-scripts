#!/usr/bin/env bash
# Detached jobs on a benchmark host that never end silently. A job runs in its own directory, logs to
# DIR/job.log and always ends by writing DIR/status.txt ("DONE exit=N elapsed_time=Xs"). A waiter can
# therefore tell a finished job from a dead one (killed, OOM, host reboot) instead of waiting for a timeout.
#   job.sh start DIR -- CMD...   run CMD in DIR, detached from the caller (ssh may disconnect)
#   job.sh wait DIR [TIMEOUT_S]  block until the job ends: exit 0 if CMD exited 0, 1 if it failed, 2 if the
#                                job died without writing its status, 3 on timeout
#   job.sh status DIR            one status line and the tail of the log
#   job.sh stop DIR              send SIGTERM to the job's process group (runners stop their server on exit)
# benchmarking/remote.mk drives these over ssh.
set -euo pipefail

main() {
    local command=${1:-} dir=${2:-}
    [[ -d $dir ]] || { echo "usage: job.sh start|wait|status|stop DIR ..." >&2; return 2; }
    shift 2
    case $command in
        start) [[ ${1:-} != -- ]] || shift; start "$dir" "$@" ;;
        wait) wait_job "$dir" "${1:-86400}" ;;
        status) status "$dir" ;;
        stop) stop "$dir" ;;
        *) echo "unknown command $command" >&2; return 2 ;;
    esac
}

# The wrapper writes its pid (the process group of the job) and, however CMD ends, the status line.
# A trap that runs a command, unlike an ignored signal, is not inherited, so CMD still dies on SIGTERM.
WRAPPER='echo $$ > job.pid
trap "echo job.sh: received SIGTERM" TERM
trap "echo job.sh: received SIGINT" INT
"$@"
rc=$?
echo "DONE exit=$rc elapsed_time=${SECONDS}s" | tee status.txt'

start() {
    local dir=$1
    shift
    (( $# )) || { echo "job.sh start: no command" >&2; return 2; }
    [[ ! -e $dir/job.pid ]] || { echo "$dir already ran a job, use a new run directory" >&2; return 1; }
    cd "$dir"
    new_session bash -c "$WRAPPER" job "$@" < /dev/null > job.log 2>&1 &
    local deadline=$((SECONDS + 10))
    until [[ -s job.pid ]]; do
        (( SECONDS < deadline )) || { echo "job did not start, see $dir/job.log" >&2; return 1; }
        sleep 0.2
    done
    echo "started job pid=$(cat job.pid) in $PWD"
}

# setsid(1) is util-linux only, so fall back to perl (on macOS) to make the job a process group leader.
new_session() {
    if command -v setsid > /dev/null; then exec setsid "$@"; else exec perl -MPOSIX -e 'POSIX::setsid(); exec @ARGV or die' "$@"; fi
}

wait_job() {
    local dir=$1 deadline=$((SECONDS + $2))
    until [[ -s $dir/status.txt ]]; do
        if ! job_alive "$dir"; then
            # The wrapper writes the status before it exits, so check again to avoid a race.
            [[ -s $dir/status.txt ]] && break
            echo "DIED without status: $dir"
            tail -n 20 "$dir/job.log"
            return 2
        fi
        (( SECONDS < deadline )) || { echo "TIMEOUT after $2 s, job still running: $dir"; return 3; }
        sleep "${JOB_POLL_S:-10}"
    done
    cat "$dir/status.txt"
    grep -q '^DONE exit=0 ' "$dir/status.txt" || { tail -n 20 "$dir/job.log"; return 1; }
}

status() {
    local dir=$1
    if [[ -s $dir/status.txt ]]; then cat "$dir/status.txt"
    elif job_alive "$dir"; then echo "RUNNING pid=$(cat "$dir/job.pid") for $(ps -o etime= -p "$(cat "$dir/job.pid")" | tr -d ' ')"
    elif [[ -e $dir/job.pid ]]; then echo "DIED without status"
    else echo "NOT STARTED"
    fi
    tail -n "${TAIL_LINES:-10}" "$dir/job.log" 2>/dev/null || true
}

stop() {
    local dir=$1
    job_alive "$dir" || { echo "no running job in $dir"; return 0; }
    kill -TERM -- "-$(cat "$dir/job.pid")"
    echo "sent SIGTERM to job $(cat "$dir/job.pid")"
}

job_alive() { [[ -s $1/job.pid ]] && kill -0 "$(cat "$1/job.pid")" 2>/dev/null; }

main "$@"
