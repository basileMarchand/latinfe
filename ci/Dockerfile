FROM ghcr.io/astral-sh/uv:0.13.13@sha256:b22461f453ec935bce4a4c3f81f6a0b108868936a28d19ba268187a561bb27af AS uv
FROM debian:13-slim@sha256:8aa5a7bf5a1955bddbe7d74fcdd0b91ab30e74362a8b73af672b0481b35b44a0
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates python3.13 python3-petsc4py-real3.22 libmumps-5.7 libblas3 liblapack3 openmpi-bin util-linux \
    && rm -rf /var/lib/apt/lists/*
COPY --from=uv /uv /usr/local/bin/uv
COPY ci/python.lock /tmp/python.lock
RUN uv pip install --no-cache --only-binary=:all: --python /usr/bin/python3.13 \
    --target /opt/python -r /tmp/python.lock scikit-fem==12.0.2
ENV HOME=/tmp OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    JAX_PLATFORMS=cpu UCX_VFS_ENABLE=n PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/work/src:/opt/python:/usr/lib/petscdir/petsc3.22/x86_64-linux-gnu-real/lib/python3/dist-packages
WORKDIR /work
ENTRYPOINT ["/usr/bin/python3.13"]
