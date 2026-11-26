# CPU image with model weights baked in, so the container runs with no internet.
#   docker build -t xraytarteeb .
#   docker run --rm -p 8000:8000 -v xrt_data:/data xraytarteeb                       # REST API
#   docker run --rm -p 7860:7860 -v xrt_data:/data xraytarteeb serve-ui --host 0.0.0.0
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    GRADIO_ANALYTICS_ENABLED=False HF_HUB_OFFLINE=1 \
    XRT_MODEL_DIR=/opt/xraytarteeb/weights XRT_DATA_DIR=/data XRT_OFFLINE=1

RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 xrt

WORKDIR /app
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install ".[api,ui,dicom]"

# The only network access happens here, at build time.
RUN XRT_OFFLINE=0 xraytarteeb download-weights --model-dir $XRT_MODEL_DIR

COPY configs ./configs
RUN mkdir -p /data /home/xrt/.config/xraytarteeb && chown -R xrt /data /home/xrt/.config
USER xrt
ENV XRT_CONFIG=/app/configs/default.yaml
VOLUME ["/data"]
EXPOSE 8000 7860 11112
ENTRYPOINT ["xraytarteeb"]
CMD ["serve-api", "--host", "0.0.0.0", "--port", "8000"]
