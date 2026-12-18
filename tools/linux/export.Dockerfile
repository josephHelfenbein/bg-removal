# Python with tools/requirements.txt, for exporting the model when the
# machine has no suitable Python of its own. tools/package_linux_docker.sh
# builds it with tools/ as the context and runs tools/export_onnx.py in it.
# PyTorch is the CPU build: the export doesn't use a GPU, and the default
# Linux build would add a few GB of CUDA libraries.
FROM python:3.12-slim-bookworm

COPY requirements.txt /tmp/requirements.txt
RUN torch=$(sed -n 's/^torch==//p' /tmp/requirements.txt) \
    && torchvision=$(sed -n 's/^torchvision==//p' /tmp/requirements.txt) \
    && pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
      "torch==$torch" "torchvision==$torchvision" \
    && pip install --no-cache-dir -r /tmp/requirements.txt
