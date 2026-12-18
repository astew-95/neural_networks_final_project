#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.." # run from repo root

# Check for correct usage
if (($# != 1)); then
    echo "Usage: $0 configs/path/to/config.yaml"
    exit 1
fi

config="$1"

if [[ ! -f "$config" ]]; then
    echo "Config not found: $config"
    exit 1
fi

name="$(basename "$config")"
name="${name%.*}"
log_dir="results/logs/$(date +%Y%m%d_%H%M%S)_$$"
mkdir -p "$log_dir"
log="$log_dir/$name.log"

echo "Starting run: $name"
echo "Output Log Writes To: $log"

# Run the config file and output results to the log file. 
"${PYTHON:-python}" -u -m cond_gfn.main train --config "$config" > "$log" 2>&1