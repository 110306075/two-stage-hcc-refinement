FROM python:3.12-slim-bookworm
ARG TORCH_INDEX=https://download.pytorch.org/whl/cu121
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /opt/hcc
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml README.md ./
COPY src/ ./src/
RUN pip install --index-url "$TORCH_INDEX" torch==2.5.1 && pip install .
RUN useradd --create-home --uid 10001 hcc
USER hcc
ENTRYPOINT ["hcc-refine"]
