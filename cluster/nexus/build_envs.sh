#!/bin/bash
# Build the webshop and vllm envs on a UMIACS nexus submit node with the package versions of the
# Zaratan envs that produced the GiGPO-7B ground truth (pinned in *-requirements.txt next to this
# script; generated from the dist-info folders of those envs), then pack them for
# cluster/local_envs.sh. The envs are built at the path the jobs unpack them to (/tmp/$USER/envs),
# so nothing needs relocating. Differences from Zaratan: the webshop env gets the CPU build of
# torch 2.6.0 (WebShop only imports it), and nmslib is left out (a pyserini dependency that is never
# imported here and has no wheel for Python 3.10).
#   CREDIT_ROOT=/fs/nexus-scratch/$USER/credit bash cluster/nexus/build_envs.sh
set -euo pipefail
: "${CREDIT_ROOT:?}"
HERE=$(cd "$(dirname "$0")" && pwd)
BUILD=${CREDIT_LOCAL_ENVS:-/tmp/$USER/envs}
export MAMBA_ROOT_PREFIX=/tmp/$USER/mamba MAMBA_PKGS_DIRS=/tmp/$USER/mamba/pkgs
export PIP_CACHE_DIR=/tmp/$USER/pip-cache UV_CACHE_DIR=/tmp/$USER/uv-cache PIP_DISABLE_PIP_VERSION_CHECK=1
MM=$CREDIT_ROOT/bin/micromamba
mkdir -p "$CREDIT_ROOT/bin" "$CREDIT_ROOT/envs" "$BUILD"
if [ ! -x "$MM" ]; then
    curl -fsSL -o "$MM.tmp" https://github.com/mamba-org/micromamba-releases/releases/download/2.0.5-0/micromamba-linux-64
    chmod +x "$MM.tmp" && mv "$MM.tmp" "$MM"
fi
echo "micromamba $("$MM" --version)"

echo "== $(date +%T) webshop env"
rm -rf "$BUILD/webshop"
"$MM" create -y -q -p "$BUILD/webshop" -c conda-forge --override-channels \
    python=3.10.21 openjdk=11.0.1 faiss-cpu=1.14.3 mkl numpy=1.26.4 packaging pip
W=$BUILD/webshop/bin/python
"$W" -m pip install -q --no-deps torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
"$W" -m pip install -q --no-deps -r "$HERE/webshop-requirements.txt"
"$W" -m pip install -q --no-deps \
    https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.7.1/en_core_web_sm-3.7.1-py3-none-any.whl
JAVA_HOME=$BUILD/webshop "$W" -c "import spacy, torch, numpy, flask; from pyserini.search.lucene import LuceneSearcher; \
spacy.load('en_core_web_sm'); print('webshop env ok: torch', torch.__version__, 'numpy', numpy.__version__)"

echo "== $(date +%T) vllm env"
rm -rf "$BUILD/vllm"
"$MM" create -y -q -p "$BUILD/vllm" -c conda-forge --override-channels python=3.10.21 pip
V=$BUILD/vllm/bin/python
"$V" -m pip install -q uv==0.12.23
"$BUILD/vllm/bin/uv" pip install -q --python "$V" --no-deps -r "$HERE/vllm-requirements.txt"
"$V" -c "import vllm, torch, transformers; print('vllm env ok:', vllm.__version__, torch.__version__, transformers.__version__)"

echo "== $(date +%T) pack"
for e in webshop vllm; do
    tar -C "$BUILD" -cf "$CREDIT_ROOT/envs/$e-env.tar.tmp" "$e"
    mv "$CREDIT_ROOT/envs/$e-env.tar.tmp" "$CREDIT_ROOT/envs/$e-env.tar"
done
ls -la "$CREDIT_ROOT/envs"
echo "== $(date +%T) done"
