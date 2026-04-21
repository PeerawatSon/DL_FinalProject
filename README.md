# ☕ Coffee Bean Quality Classification & Detection

This project leverages Deep Learning to classify the quality of coffee beans. Using various Convolutional Neural Network (CNN) architectures and Vision Transformers (ViT), we aim to identify defects such as black beans, broken beans, immature beans, and insect-damaged beans, alongside normal, high-quality beans.

---

## 🚀 Project Overview

The project is structured into three main iterations, each exploring different model architectures and techniques to improve performance and real-time capabilities.

### 📁 Iteration 1: Baseline Models
- **SimpleCNN**: A basic CNN architecture with 3 convolutional layers.
- **DropoutCNN**: An enhanced version of SimpleCNN with Dropout layers to prevent overfitting.
- **CoffeeBeanCNN**: A custom-tuned CNN specifically for this dataset.
- **Objective**: Establish a performance baseline for the classification task.

### 📁 Iteration 2: Pretrained Architectures
- **ResNet-18**: Utilizing transfer learning with the classic Residual Network.
- **EfficientNet-B0**: Exploring the efficiency of scaled neural networks.
- **Objective**: Improve accuracy using state-of-the-art pretrained models.

### 📁 Iteration 3: Advanced Models & Real-time Detection
- **Vision Transformer (ViT-B/16)**: Applying transformer-based architectures to image classification.
- **EfficientNet-V2S**: Using the second version of EfficientNet for better speed and accuracy.
- **ConvNeXt-Tiny**: A modern CNN architecture that mimics transformer blocks.
- **Real-time Detection**: A custom implementation combining bean segmentation and classification for real-time video/image analysis.

---

## 🛠 Docker Environment Setup

Using Docker ensures a consistent environment for training and inference, resolving issues with library versions and system dependencies.

### 📋 Prerequisites
- [Docker Desktop](https://www.docker.com/products/docker-desktop) (for macOS/Windows) or [Docker Engine](https://docs.docker.com/engine/install/) (for Linux).
- [Docker Compose](https://docs.docker.com/compose/install/).

### 🏗 Build & Run
1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd DL_FinalProject
   ```
2. **Build the image**:
   ```bash
   docker-compose build
   ```
3. **Start the containers**:
   ```bash
   docker-compose up -d
   ```

---

## 📖 Usage Guide

### 🏋️ Training a Model
To train a model from Iteration 3 (e.g., ViT-B/16):
1. **Enter the container**:
   ```bash
   docker exec -it coffee-bean-app /bin/bash
   ```
2. **Execute the trainer**:
   ```bash
   cd Iteration3
   python trainer.py
   ```
   *The script automatically detects the dataset location and hardware acceleration (CUDA/MPS/CPU).*

### 🔍 Real-time Detection
The `realtime_detect.py` script identifies beans in a video or image, segments them, and classifies their quality in real-time.

**Run detection inside Docker**:
```bash
docker exec -it coffee-bean-app /bin/bash -c "cd Iteration3 && python realtime_detect.py"
```

*Note: For GUI-based detection (OpenCV window) inside Docker on macOS/Linux, see the "X11 Forwarding" section below.*

---

## 📊 Monitoring Progress (TensorBoard)
TensorBoard starts automatically on port `6007`.
- **URL**: [http://localhost:6007](http://localhost:6007)
- **Log Source**: Configured to `Iteration3/runs` by default in `docker-compose.yml`.

To view logs for Iteration 1 or 2, update the `logdir` path in `docker-compose.yml` and restart:
```bash
docker-compose up -d --force-recreate tensorboard
```

---

## ⚙️ Hardware Acceleration & GUI Forwarding

### 🖥 NVIDIA GPU (Linux)
To enable GPU training on Linux:
1. Use a CUDA-enabled base image in `Dockerfile`: `pytorch/pytorch:2.1.0-cuda12.1-cudnn8-runtime`.
2. Uncomment the `deploy` section in `docker-compose.yml`.

### 🖥 X11 Forwarding (For `realtime_detect.py` GUI)
#### macOS (XQuartz)
1. Install [XQuartz](https://www.xquartz.org/).
2. In XQuartz Settings > Security, check "Allow connections from network clients".
3. Run `xhost +localhost` on your host machine.
4. The `DISPLAY` environment variable in `docker-compose.yml` is set to `host.docker.internal:0`.

#### Linux
1. Run `xhost +local:docker` on your host.
2. Update the `volumes` in `docker-compose.yml` to include `- /tmp/.X11-unix:/tmp/.X11-unix`.

---

## 📂 Project Structure
```text
/app
├── baseline/        # Iteration 1 models and notebooks
├── Iteration2/      # Iteration 2 pretrained models
├── Iteration3/      # Iteration 3 ViT/ConvNeXt models
│   ├── model.py           # Model definitions
│   ├── trainer.py         # Training script
│   ├── realtime_detect.py # Real-time detection & classification
│   └── runs/              # TensorBoard logs
├── Coffee bean.../  # Dataset (YOLOv11 format)
└── requirements.txt # Dependencies
```

---

## ❓ Troubleshooting
- **No Space Left**: If you encounter disk space errors, run `docker system prune` or clear large `.pth` files.
- **OpenCV Display Error**: Ensure X11 server is running and `xhost` permissions are granted.
- **Apple Silicon (MPS)**: Docker for Mac does not yet support MPS acceleration. For fast training on Mac, run `python trainer.py` directly on the host machine.
