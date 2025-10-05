FROM nvidia/cuda:11.8.0-cudnn8-devel-ubuntu22.04

# Set CUDA architecture for RTX 4090
ENV TORCH_CUDA_ARCH_LIST="8.9+PTX"
ENV CONDA_ACCEPT_LICENSES=true
ENV DEBIAN_FRONTEND=noninteractive
WORKDIR /app

# --- System dependencies ---
RUN apt-get update && apt-get install -y \
    git wget build-essential cmake \
    libgl1-mesa-glx libxml2-dev zlib1g-dev \
    python3-pip python3-dev nano vim libglm-dev \
    && rm -rf /var/lib/apt/lists/*

# --- Install Miniconda ---
RUN wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O miniconda.sh && \
    bash miniconda.sh -b -p /opt/conda && rm miniconda.sh
ENV PATH=/opt/conda/bin:$PATH

# --- Clone TRELLIS ---
RUN git clone --recurse-submodules https://github.com/microsoft/TRELLIS.git
WORKDIR /app/TRELLIS

# --- Create environment ---
COPY environment.yml .
RUN conda env create -f environment.yml && conda clean -afy

# --- Switch shell into trellis env for all following RUNs ---
SHELL ["conda", "run", "-n", "trellis", "/bin/bash", "-c"]

# --- Install additional Python packages ---
RUN pip install torch==2.4.0+cu118 torchvision==0.19.0+cu118 \
    --extra-index-url https://download.pytorch.org/whl/cu118 && \
    pip install nvidia-ml-py gradio gradio-litmodel3d imageio imageio-ffmpeg \
    easydict rembg onnxruntime-gpu plyfile trimesh pyvista \
    pymeshfix python-igraph safetensors spconv-cu118 \
    transformers open3d utils3d

# --- Install Kaolin ---
RUN pip install kaolin -f https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.4.0_cu118.html

# --- Install nvdiffrast ---
RUN cd /app && git clone https://github.com/NVlabs/nvdiffrast.git && cd nvdiffrast && pip install .

# --- Reinstall Ninja cleanly ---
RUN pip install --no-cache-dir ninja==1.10.2.3 && ninja --version

# --- Install diff-gaussian-rasterization ---
RUN cd /app && git clone https://github.com/autonomousvision/mip-splatting.git && \
    cd mip-splatting/submodules/diff-gaussian-rasterization && pip install -e .

# --- Install xformers ---
RUN pip install xformers==0.0.27.post2 --index-url https://download.pytorch.org/whl/cu118

# --- Install flash-attn ---
RUN pip uninstall -y flash-attn && MAX_JOBS=8 pip install flash-attn==2.3.6 --no-build-isolation

# --- Install DISO ---
RUN cd /app && git clone https://github.com/SarahWeiii/diso.git && cd diso && pip install -v .

# --- Install utils3d ---
RUN pip install git+https://github.com/EasternJournalist/utils3d.git#egg=utils3d

# --- Environment variables ---
ENV PYTHONPATH=/app/TRELLIS
ENV DISPLAY=:99

# --- Patch app.py for external access ---
RUN sed -i 's/demo.launch()/demo.launch(server_name="0.0.0.0")/' /app/TRELLIS/app.py

# --- Expose Gradio port ---
EXPOSE 7860

# --- Default command ---
CMD ["conda", "run", "-n", "trellis", "python", "app.py"]
