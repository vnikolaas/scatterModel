FROM --platform=linux/arm64 python:3.11-slim

WORKDIR /workspace

RUN apt-get update && apt-get install -y \
    gcc \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
    numpy==2.2.6 \
    scipy==1.13.0 \
    matplotlib==3.10.8 \
    jupyter \
    jupyterlab \
    notebook \
    miepython==3.2.0 \
    PyMieScatt==1.8.1.1 \
    pandas \
    requests

EXPOSE 8888

CMD ["jupyter", "lab", \
     "--ip=0.0.0.0", \
     "--port=8888", \
     "--no-browser", \
     "--allow-root", \
     "--NotebookApp.token=''", \
     "--NotebookApp.password=''"]
