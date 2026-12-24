# syntax=docker/dockerfile:1
ARG PROTEIN_FASTA_REVISION=9bee310caec351011b8339198f85ddf6eb06a808
FROM python:3.12-slim-bookworm AS base
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    PATH=/opt/venv/bin:$PATH
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 libstdc++6 \
    && rm -rf /var/lib/apt/lists/*

FROM base AS build
ARG PROTEIN_FASTA_REVISION
COPY --from=ghcr.io/astral-sh/uv:0.12.17 /uv /usr/local/bin/uv
RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /build
COPY pyproject.toml README.md ./
COPY docker/constraints.txt /build/constraints.txt
COPY src/ src/
ENV UV_HTTP_TIMEOUT=300 UV_LINK_MODE=copy
RUN uv venv /opt/venv --python /usr/local/bin/python3.12 \
    && uv pip install --no-cache --python /opt/venv/bin/python --torch-backend cpu \
       -c constraints.txt '.[torch,prosit,compomics,ms2pip,alpha,test]' \
    && uv pip check --python /opt/venv/bin/python \
    && /opt/venv/bin/python -c 'from importlib.metadata import distribution; import json, os; assert json.loads(distribution("protein-fasta").read_text("direct_url.json"))["vcs_info"]["commit_id"] == os.environ["PROTEIN_FASTA_REVISION"]'

FROM base AS runtime
ARG REVISION
ARG PROTEIN_FASTA_REVISION
LABEL org.opencontainers.image.source="https://github.com/wolski/peptide-predictors" \
      org.opencontainers.image.revision="$REVISION" \
      io.github.anndata-omics-bridge.protein-fasta.revision="$PROTEIN_FASTA_REVISION"
COPY --from=build /opt/ /opt/
COPY benchmarks/linux/ /opt/benchmarks/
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
