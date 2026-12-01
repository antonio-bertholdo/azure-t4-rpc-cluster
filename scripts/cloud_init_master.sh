#!/bin/bash
set -euxo pipefail
export DEBIAN_FRONTEND=noninteractive
export PATH="/usr/local/cuda/bin:$PATH"

apt-get update -y
apt-get install -y git cmake ninja-build build-essential libcurl4-openssl-dev python3-pip aria2

if [ ! -d /opt/llama.cpp ]; then
  git clone --depth 1 https://github.com/ggml-org/llama.cpp.git /opt/llama.cpp
fi

cd /opt/llama.cpp
cmake -B build -G Ninja \
  -DGGML_CUDA=ON \
  -DGGML_RPC=ON \
  -DCMAKE_CUDA_ARCHITECTURES=75 \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build --target llama-server llama-cli ggml-rpc-server -j"$(nproc)"

mkdir -p /mnt/models
chmod 777 /mnt/models
echo "MASTER_READY" > /tmp/cluster_ready
