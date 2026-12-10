#!/bin/bash
# Run test_replay_cpu.py on a login node (no GPU): verl-agent with the replay patch applied, the
# verl env unpacked to node-local /tmp (cluster/local_envs.sh style), Qwen tokenizer from the HF cache.
# Usage: bash train/run_cpu_test.sh VERL_AGENT_DIR VERL_ENV_DIR [MODEL]
set -eu
V=$1; ENV=$2; MODEL=${3:-Qwen/Qwen2.5-1.5B-Instruct}
export PATH=$ENV/bin:$PATH JAVA_HOME=$ENV
export JAVA_TOOL_OPTIONS="-XX:ActiveProcessorCount=1 -XX:+UseSerialGC" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 RAY_TMPDIR=/tmp/$USER/ray
cd "$V"
export PYTHONPATH=$V${PYTHONPATH:+:$PYTHONPATH}  # the env's editable install (.pth) points at credit/verl-agent
python "$(cd "$(dirname "$0")" && pwd)/test_replay_cpu.py" "$MODEL"
