#!/usr/bin/env bash
# Run a list of jobs from stdin, JOBS at a time. One line: "<name> <command...>"
set -u; mkdir -p runs/logs
xargs -P "${JOBS:-2}" -L 1 bash -c 'n=$0; [ -f "runs/$n/info.json" ] || "$@" > "runs/logs/$n.log" 2>&1'
