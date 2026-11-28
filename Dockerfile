# 问答服务（rag_api.py）镜像。只装 CPU 版 torch；模型不打进镜像，运行时挂载宿主机的 Hugging Face 缓存。
# 用法见 docker-compose.yml 与 README「用 Docker 运行」。
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HUB_OFFLINE=1 \
    RAG_API_HOST=0.0.0.0 \
    RAG_API_PORT=8002

WORKDIR /app

# torch 与锁文件同版本，但取 PyTorch 官方 CPU 源，避免 Linux 上默认带的几个 GB 的 CUDA 依赖。
RUN pip install --no-cache-dir torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu

# 其余依赖由 rag_api.py.lock 导出，版本与本地实验一致。
COPY docker/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

COPY *.py ./
COPY data/corpora ./data/corpora

EXPOSE 8002
HEALTHCHECK --interval=10s --timeout=5s --start-period=120s --retries=30 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8002/health', timeout=3)"
CMD ["python", "rag_api.py"]
