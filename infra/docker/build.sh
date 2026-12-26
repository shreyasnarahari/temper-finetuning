#!/usr/bin/env bash
# Build one image from a clean commit: infra/docker/build.sh train|serve
set -euo pipefail
cd "$(dirname "$0")/../.."
group="${1:?usage: infra/docker/build.sh train|serve}"
if [ -n "$(git status --porcelain -- pyproject.toml uv.lock packages configs infra)" ]; then
  echo "commit the image inputs first, so the tag names exactly what was built" >&2
  exit 1
fi
sha="$(git rev-parse HEAD)"
repository="$(python3 -c "import json; print(json.load(open('configs/images.json'))['$group']['repository'])")"
docker build --file "infra/docker/${group}.Dockerfile" --build-arg "CODE_SHA=${sha}" \
  --tag "${repository}:${sha}" .
echo "built ${repository}:${sha}"
