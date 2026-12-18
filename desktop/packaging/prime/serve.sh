#!/usr/bin/env bash
# Private single-user inference stack. Run on an isolated NVIDIA Linux host.
set +x
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
exec /usr/bin/python3 -I -B packaging/prime/supervisor.py
