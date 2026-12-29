ARG TARGETARCH
ARG BASE=modelbench-python:3.12.16-${TARGETARCH}
FROM ${BASE} AS deps
ARG TARGETARCH
ARG VARIANT=lite
WORKDIR /build
COPY uv.lock packaging/install_deps.py ./
COPY local/docker/${TARGETARCH}/packages.txt ./
COPY local/docker/${TARGETARCH}/wheels/ wheels/
RUN python install_deps.py "$VARIANT"

FROM ${BASE}
ARG VARIANT=lite
ENV MODELBENCH_VARIANT=${VARIANT} PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    PYTHONPATH=/opt/modelbench:/opt/site HOME=/tmp OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    HF_HUB_DISABLE_TELEMETRY=1 TRANSFORMERS_VERBOSITY=error
WORKDIR /opt/modelbench
COPY --from=deps /opt/site /opt/site
COPY modelbench/ modelbench/
USER 65534:65534
RUN python -c "import modelbench.engine, tiktoken; from transformers import AutoTokenizer; from modelbench.report import page" && python -m modelbench --version
WORKDIR /tmp
ENTRYPOINT ["python","-m","modelbench"]
