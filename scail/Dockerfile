FROM pytorch/pytorch:2.14.0-cuda13.0-cudnn9-runtime
ENV PIP_BREAK_SYSTEM_PACKAGES=1 COMFY_ROOT=/opt/ComfyUI HENGE_MODELS_DIR=/opt/ComfyUI/models PYTHONUNBUFFERED=1
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends git ffmpeg ca-certificates libgl1 libglib2.0-0 fonts-dejavu-core && rm -rf /var/lib/apt/lists/*
WORKDIR /studio
COPY scail/files.json scail/lock.py ./
RUN python lock.py
RUN git clone --filter=blob:none --no-checkout https://github.com/alisson-anjos/Henge.git /app && git -C /app checkout a9f5efa82087cbdb2a6a5396be98c2565304e00a && rm -rf /app/.git
RUN git clone https://github.com/comfyanonymous/ComfyUI.git /opt/ComfyUI && git -C /opt/ComfyUI checkout 35060f0156181ae78a86b10f098f67ce8e83697f && rm -rf /opt/ComfyUI/.git \
 && git clone https://github.com/alisson-anjos/ComfyUI-BFSNodes.git /opt/ComfyUI/custom_nodes/bfsnodes && git -C /opt/ComfyUI/custom_nodes/bfsnodes checkout 6df4276ae9666e70a54be28c605338390010ce8a && rm -rf /opt/ComfyUI/custom_nodes/bfsnodes/.git \
 && ln -s /app/backend/comfy_nodes/henge /opt/ComfyUI/custom_nodes/henge
RUN python -m pip freeze | grep -iE '^(torch|torchvision|torchaudio)==' > /tmp/torch.txt && python -m pip install --no-cache-dir -c /tmp/torch.txt -r /opt/ComfyUI/requirements.txt -r /opt/ComfyUI/custom_nodes/bfsnodes/requirements.txt -r /app/backend/requirements.txt Flask==3.1.3 waitress==3.0.2
COPY henge/install.py henge/blend.py ./
COPY scail/finish.py /app/backend/comfy_nodes/henge/finish.py
COPY scail/masks.py /app/backend/comfy_nodes/henge/paw_masks.py
RUN python install.py && echo 'from .finish import PawFinish' >> /app/backend/comfy_nodes/henge/__init__.py && echo 'NODE_CLASS_MAPPINGS["PawFinish"]=PawFinish' >> /app/backend/comfy_nodes/henge/__init__.py && echo 'from .paw_masks import PawMotionMasks' >> /app/backend/comfy_nodes/henge/__init__.py && echo 'NODE_CLASS_MAPPINGS["PawMotionMasks"]=PawMotionMasks' >> /app/backend/comfy_nodes/henge/__init__.py
COPY scail/scene.py scail/test_scene7.py scail/test_silhouette.py scail/test_finish.py ./
COPY scail/silhouette.py /app/backend/comfy_nodes/henge/silhouette.py
COPY scail/install_silhouette.py ./
RUN python install_silhouette.py && PYTHONPATH=/app/backend/comfy_nodes/henge python -m unittest test_silhouette test_finish test_scene7
COPY idle.py scail/server.py models.py scail/index.html scail/engine.py scail/check.py ./
RUN sed -i 's/opening.webp/opening.png/g' server.py && sed -i 's|/workspace/pet-studio|/workspace/henge/models|g' server.py models.py && sed -i 's/0.5–10 seconds/0.5–10 seconds · experimental/g' index.html && python check.py && python -c "import server, torch; assert torch.version.cuda"
EXPOSE 7860
HEALTHCHECK CMD python -c "import requests;requests.get('http://127.0.0.1:7860/health',timeout=5).raise_for_status()"
ENTRYPOINT ["python","server.py"]
