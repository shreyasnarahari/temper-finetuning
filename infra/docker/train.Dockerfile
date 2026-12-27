# One image for the smoke test, SFT, DPO, GRPO and the exports. Build from the repository root:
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

# The exported list changes only when this group's packages change, so other edits to uv.lock do
# not download and push these gigabytes again. build.sh writes the file.
COPY infra/docker/.requirements/train.txt /opt/temper/requirements.txt
RUN uv venv /opt/venv \
 && uv pip sync --python /opt/venv --require-hashes /opt/temper/requirements.txt

# Triton compiles its CUDA driver shim on first use, which needs gcc and Python.h. Installed after
# the dependency layer so that a change here does not download it again.
RUN apt-get update \
 && apt-get install -y --no-install-recommends g++ gcc libc6-dev python3.12-dev \
 && rm -rf /var/lib/apt/lists/*

# llama.cpp converts and quantizes GGUF files. Pinned by commit and checksum, and placed before the code,
# so that an edit does not download it again.
COPY configs/export/llama_cpp.json infra/docker/install_llama_cpp.py /opt/temper/
RUN python /opt/temper/install_llama_cpp.py /opt/temper/llama_cpp.json /opt/llama.cpp cpu source

COPY pyproject.toml uv.lock .python-version ./
COPY packages packages
COPY configs configs
COPY infra/docker/write_image_json.py /opt/temper/
# Modal requires pip next to python in a registry image. uv environments leave it out.
RUN uv sync --locked --no-default-groups --group export --no-editable \
 && uv pip install --python /opt/venv pip==26.3.1 \
 && python -m pip --version

ARG CODE_SHA
RUN python /opt/temper/write_image_json.py export "${CODE_SHA}" \
 && python -c "import temper_cloud.entrypoint, temper_train.smoke, torch, transformers, trl, peft, datasets, bitsandbytes, llmcompressor" \
 && /opt/llama.cpp/bin/llama-quantize --help > /dev/null
CMD ["python", "-m", "temper_cloud.entrypoint"]
