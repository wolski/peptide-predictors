# syntax=docker/dockerfile:1
FROM python:3.11-slim-bookworm AS base
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    PATH=/opt/venv/bin:$PATH
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 libstdc++6 \
    && rm -rf /var/lib/apt/lists/*

FROM base AS build
COPY --from=ghcr.io/astral-sh/uv:0.12.17 /uv /usr/local/bin/uv
RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /build
COPY pyproject.toml README.md ./
COPY docker/constraints.txt /build/constraints.txt
COPY src/ src/
ENV UV_HTTP_TIMEOUT=300 UV_LINK_MODE=copy
RUN uv venv /opt/venv --python /usr/local/bin/python3.11 \
    && uv pip install --no-cache --python /opt/venv/bin/python --torch-backend cpu \
       -c constraints.txt '.[torch,prosit,compomics,ms2pip,alpha,test]' \
    && uv pip check --python /opt/venv/bin/python

FROM base AS runtime
ARG REVISION
LABEL org.opencontainers.image.source="https://github.com/wolski/peptide-predictors" \
      org.opencontainers.image.revision="$REVISION"
COPY --from=build /opt/venv /opt/venv
COPY pyproject.toml /opt/pyproject.toml
COPY tests/ /opt/tests/
COPY examples/orbitrap.json /opt/examples/orbitrap.json
ENV HOME=/tmp HOME_DIR=/tmp PEPTIDE_MODELS=/models HF_HUB_OFFLINE=1 \
    NUMBA_CACHE_DIR=/tmp/numba NUMBA_NUM_THREADS=1 KERAS_HOME=/tmp/keras \
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 TF_CPP_MIN_LOG_LEVEL=2
WORKDIR /work
USER 65532:65532
ENTRYPOINT ["peptide-predictors"]
CMD ["--help"]
