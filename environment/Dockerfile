# hash:sha256:2a4f8cc50c28bc83b43f69448bc19ab024d1d55a79e52fec8e2aaf1413bbd61d
FROM registry.codeocean.com/codeocean/py-r:python3.10.12-R4.2.3-IRkernel-ubuntu22.04

ARG DEBIAN_FRONTEND=noninteractive

RUN pip install -U --no-cache-dir \
    brokenaxes==0.6.2 \
    krippendorff==0.8.1 \
    lazy-loader==0.2 \
    librosa==0.10.0.post2 \
    matplotlib==3.7.3 \
    numpy==1.23.5 \
    pandas==1.3.4 \
    scikit-learn==1.6.1 \
    scipy==1.10.1 \
    seaborn==0.13.2 \
    soundfile==0.13.1 \
    soxr==1.0.0 \
    speechbrain==1.0.3 \
    torch==2.6.0 \
    tqdm==4.67.1 \
    transformers==4.31.0

ADD "https://github.com/coder/code-server/releases/download/v4.100.3/code-server-4.100.3-linux-amd64.tar.gz" /.code-server/code-server.tar.gz
	
RUN cd /.code-server \
    && tar -xvf code-server.tar.gz \
    && rm code-server.tar.gz \
    && ln -s /.code-server/code-server-4.100.3-linux-amd64/bin/code-server /usr/bin/code-server \
    && mkdir -p /.vscode/extensions

RUN code-server --extensions-dir="/.vscode/extensions" --install-extension ms-python.python \
    && code-server --extensions-dir="/.vscode/extensions" --install-extension ms-toolsai.jupyter \
    && code-server --extensions-dir="/.vscode/extensions" --install-extension reditorsupport.r \
    && code-server --extensions-dir="/.vscode/extensions" --install-extension saoudrizwan.claude-dev
