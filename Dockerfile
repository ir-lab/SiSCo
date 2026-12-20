# SiSCo (IROS 2024): LLM-synthesised visual signals for human-robot communication.
# Ubuntu 20.04 / Python 3.8 / ROS Noetic as in the README, plus a local Ollama server that
# stands in for the paid OpenAI API (GPT-4-Turbo in the paper).
#
# Build:
#   docker build -t osrr/ir-lab__sisco:demo .
# Run the headless demo (six Table I problems; the model is pulled into ./models on first run):
#   mkdir -p models out
#   docker run --rm --gpus all --cpus=3 --user "$(id -u):$(id -g)" \
#     -v "$PWD/models:/models" -v "$PWD/out:/out" -e DEMO_OUT=/out osrr/ir-lab__sisco:demo
# CPU only (slow): replace --gpus all by -e NVIDIA_VISIBLE_DEVICES=void
# Other model: -e DEMO_MODEL=qwen2.5-coder:14b   Real GPT-4-Turbo (paid key, not tested):
#   -e OPENAI_BASE_URL=https://api.openai.com/v1 -e OPENAI_API_KEY=... and run
#   python3 /opt/sisco/docker/sisco_demo.py instead of run_demo.sh
# Not containerised: human_robot_teaming_exp.py (needs the UR5 robot, a projector and a camera).
FROM ollama/ollama:0.13.5 AS ollama

FROM ros:noetic-ros-base

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    MAKEFLAGS=-j3 \
    PYTHONUNBUFFERED=1

# The base image points apt at snapshots.ros.org (now HTTP 403); rospy is already installed
# and no ROS apt package is needed, so that source is dropped.
RUN rm -f /etc/apt/sources.list.d/ros*.list \
    && apt-get update && apt-get install -y --no-install-recommends \
        python3-pip python3-tk libcairo2 libgl1 libglib2.0-0 ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*

# requirements.txt with versions from the paper's era (early 2024) that still install on
# Python 3.8; PySimpleGUI 4.60.5 was removed from PyPI -> FreeSimpleGUI (its LGPL fork);
# opencv headless (no window is opened); httpx<0.28 for openai 1.x clients of that age.
RUN python3 -m pip install --upgrade "pip<24.1" \
    && python3 -m pip install \
        "numpy==1.24.4" "opencv-python-headless==4.9.0.80" \
        "openai==1.30.5" "httpx==0.27.2" "vertexai==1.49.0" \
        "cairosvg==2.7.1" "text2svg==0.3.0" "FreeSimpleGUI==5.1.1" \
        em catkin_pkg psutil pyyaml rospkg requests tqdm transforms3d

COPY --from=ollama /usr/bin/ollama /usr/bin/ollama
COPY --from=ollama /usr/lib/ollama /usr/lib/ollama
ENV OLLAMA_MODELS=/models \
    OLLAMA_HOST=127.0.0.1:11434 \
    OLLAMA_CONTEXT_LENGTH=16384 \
    HOME=/tmp \
    SISCO_ROOT=/opt/sisco

COPY . /opt/sisco
RUN useradd -m -u 1000 sisco 2>/dev/null || useradd -m sisco; \
    mkdir -p /models /out && chmod 777 /models /out \
    && chmod -R a+rwX /opt/sisco && chmod +x /opt/sisco/docker/run_demo.sh

WORKDIR /opt/sisco
USER sisco
CMD ["bash", "-c", "source /opt/ros/noetic/setup.bash && exec /opt/sisco/docker/run_demo.sh"]
