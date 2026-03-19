#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EXTERNAL_DIR="${ROOT_DIR}/external"
WEBSHOP_DIR="${EXTERNAL_DIR}/WebShop"

SIZE="${1:-small}"   # small | all

mkdir -p "${EXTERNAL_DIR}"

if [[ ! -d "${WEBSHOP_DIR}" ]]; then
  # Shallow clone to avoid slow/full history download.
  git clone --depth 1 --single-branch https://github.com/princeton-nlp/WebShop.git "${WEBSHOP_DIR}"
fi

cd "${WEBSHOP_DIR}"

# Follow upstream instructions: downloads data + sample trajectories
chmod +x setup.sh
./setup.sh -d "${SIZE}"

echo
echo "WebShop downloaded into: ${WEBSHOP_DIR}"
echo "Next: create a venv and install requirements (see README)."

