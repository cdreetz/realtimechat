#!/bin/bash
set -eu
cd "$(dirname "$0")"
export PATH=/usr/bin:/bin:/usr/sbin:/sbin
exec /usr/bin/python3 -EsB packaging/macos/setup_access.py --setup-tested
