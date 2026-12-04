#!/bin/bash
# Package the settings review for the Nightscout VM into build/aapsreview/: the app's source, its pinned requirements
# (from uv.lock, without the optional PyTorch and the development tools), the systemd units, the nginx snippet and
# install.sh. Copy the folder to the VM and run install.sh there with sudo (see the README).
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
out="$root/build/aapsreview"
rm -rf "$out"
mkdir -p "$out"
tar -czf "$out/app.tar.gz" -C "$root" --exclude='__pycache__' --exclude='*.pyc' pyproject.toml src
uv export --project "$root" --frozen --no-dev --no-hashes --no-emit-project --output-file "$out/requirements.txt" >/dev/null
cp "$root"/deploy/{aapsreview.service,aapsreview.timer,nginx-aapsreview.conf,install.sh} "$out/"
echo "Packaged into $out"
