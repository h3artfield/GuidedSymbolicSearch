#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
if [ -d "$HOME/.elan/bin" ]; then
  export PATH="$HOME/.elan/bin:$PATH"
fi
lake update
lake build
