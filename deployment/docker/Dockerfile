# The build must provide a reviewed, digest-pinned Python 3.8 base image.
ARG PYTHON_BASE_IMAGE
FROM ${PYTHON_BASE_IMAGE}

# This image is the CPU/API baseline. Production must point this argument at a
# reviewed internal wheel mirror; a separate GPU image will own the CUDA stack.
ARG PYPI_INDEX_URL
ARG PYTORCH_CPU_INDEX_URL
ARG PYTORCH_VERSION=2.4.1

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /opt/dsnnml

COPY deployment/docker/requirements-service-py38.lock /tmp/requirements-service-py38.lock
RUN test -n "${PYPI_INDEX_URL}" \
    && test -n "${PYTORCH_CPU_INDEX_URL}" \
    && python -m pip install \
        --index-url "${PYPI_INDEX_URL}" \
        --upgrade \
        "pip==25.0.1" \
        "setuptools==75.3.2" \
        "wheel==0.45.1" \
    && python -m pip install \
        --index-url "${PYTORCH_CPU_INDEX_URL}" \
        --no-deps \
        "torch==${PYTORCH_VERSION}" \
    && python -m pip install \
        --index-url "${PYPI_INDEX_URL}" \
        --requirement /tmp/requirements-service-py38.lock

COPY . /opt/dsnnml
RUN python -m pip install --no-build-isolation --no-deps ".[service]" \
    && python -m pip check \
    && python -c "import torch; assert torch.__version__.split('+', 1)[0] == '${PYTORCH_VERSION}', torch.__version__; assert torch.version.cuda is None, torch.__version__" \
    && groupadd --gid 10001 dsnnml \
    && useradd --uid 10001 --gid 10001 --no-create-home --shell /usr/sbin/nologin dsnnml

USER 10001:10001

CMD ["python", "scripts/serve.py", "--host", "0.0.0.0", "--port", "8080"]
