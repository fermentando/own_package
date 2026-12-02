#!/usr/bin/env bash

set -euo pipefail

# Run weekly from cron, for example:
# 0 0 * * 0 /u/ferhi/own_package/touch_all_files_weekly.sh
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

find "$script_dir" -type f -exec touch -- {} +
