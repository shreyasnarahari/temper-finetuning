# One image for the smoke test, SFT, DPO and GRPO. Build from the repository root:
#   infra/docker/build.sh train
# Avoids BuildKit-only syntax so that it also builds without buildx.
FROM ghcr.io/astral-sh/uv:0.14.0 AS uv

FROM nvidia/cuda:13.0.3-base-ubuntu24.04@sha256:7c7413a56200486f71f181cad9310f6fd31b6bb21816ade15fc9c1e1e927a5c1
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates git python3.12 python3.12-venv \
 && rm -rf /var/lib/apt/lists/*
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON=/usr/bin/python3.12 \
    UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1 \
    PYTHONUNBUFFERED=1 \
    PATH=/opt/venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
WORKDIR /opt/temper/src

# Dependencies change rarely and take gigabytes, so they get their own layer.
COPY pyproject.toml uv.lock .python-version ./
COPY packages/sandbox/pyproject.toml packages/sandbox/
COPY packages/engine/pyproject.toml packages/engine/
COPY packages/train/pyproject.toml packages/train/
COPY packages/evalkit/pyproject.toml packages/evalkit/
COPY packages/cloud/pyproject.toml packages/cloud/
RUN uv sync --locked --no-default-groups --group train --no-install-workspace

COPY packages packages
COPY configs configs
COPY infra/docker/write_image_json.py /opt/temper/
RUN uv sync --locked --no-default-groups --group train --no-editable

ARG CODE_SHA
RUN python /opt/temper/write_image_json.py train "${CODE_SHA}" \
 && python -c "import temper_cloud.entrypoint, temper_train.smoke, torch, transformers, trl, peft, datasets, bitsandbytes"
CMD ["python", "-m", "temper_cloud.entrypoint"]
