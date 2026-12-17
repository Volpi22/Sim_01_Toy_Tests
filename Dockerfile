# Runtime environment for the IoBNT adaptive-dosing experiments (Branch II).
# The repository is mounted at /work at run time (see run_container.sh), so the
# image holds only the environment and code changes need no rebuild.
FROM python:3.10.19-slim-bookworm

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib

# torch 2.9.1 with CUDA 12.8 (works on CPU too; the host driver supports CUDA 13.0).
# Wheels only, PyPI for ordinary dependencies; the +cu128 local version pins the CUDA build.
RUN pip install --only-binary=:all: \
      --index-url https://pypi.org/simple \
      --extra-index-url https://download.pytorch.org/whl/cu128 \
      torch==2.9.1+cu128 typing-extensions==4.15.0

# requirements-container.txt lists the direct dependencies; the .lock file pins
# the full resolved set so rebuilding gives the same environment.
COPY requirements-container.lock /tmp/requirements-container.lock
RUN pip install --only-binary=:all: -r /tmp/requirements-container.lock

WORKDIR /work
CMD ["python", "--version"]
