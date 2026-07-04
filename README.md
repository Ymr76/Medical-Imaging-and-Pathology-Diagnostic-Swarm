# 🏥 Multi-Agent Medical CT Scan Analysis Swarm

A multi-modal AI system that combines **Computer Vision** (Swin Transformer) with **Agentic Workflows** (CrewAI & Google Gemini) to autonomously analyze chest CT scans, formulate a clinical diagnosis, and generate a professional medical report.

Features a sleek, native drag-and-drop desktop application built with PyQt6.

## 🌟 Architecture Overview

This project uses a 3-tier architecture:
1. **Vision Model Layer**: A fine-tuned Swin-Tiny Transformer (PyTorch) trained on a Kaggle Chest CT Scan dataset.
2. **CrewAI Orchestration**: Three sequential agents (Diagnostic Radiologist, Medical Diagnostician, and Reporting Specialist).
3. **Native UI Layer**: A modern, non-blocking PyQt6 drag-and-drop desktop window.

Read the full architecture breakdown in [ARCHITECTURE.md](ARCHITECTURE.md).

---

## 🚀 Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/Ymr76/Medical-Imaging-and-Pathology-Diagnostic-Swarm.git
cd Medical-Imaging-and-Pathology-Diagnostic-Swarm
```

### 2. Setup the Environment
It is highly recommended to use a virtual environment:
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Mac/Linux
source venv/bin/activate

pip install -r requirements.txt
```

### 3. Add Your API Keys
This system requires a **Google Gemini API Key** to power the CrewAI reasoning engine.

1. Copy the example environment file:
   ```bash
   cp .env.example .env
   ```
2. Open the newly created `.env` file and insert your API key:
   ```ini
   GEMINI_API_KEY="your_api_key_here"
   ```
   *(You can get a free Gemini API key from [Google AI Studio](https://aistudio.google.com/app/apikey))*

### 4. (Optional) Download Dataset & Train the Vision Model
If you want to train the model from scratch on your own machine:
1. Add your `KAGGLE_KEY` to the `.env` file.
2. Run the downloader: `python download_dataset.py`
3. Run the trainer: `python train_swin.py`

*(Note: If a pre-trained `models/swin_chest_ct.pth` is provided in a release, you can skip this step).*

### 5. Launch the Desktop Application
To start the native drag-and-drop interface:
```bash
python app.py
```
Simply drag a `.jpg` or `.png` CT scan into the window and watch the agents collaborate in real-time!

## ⚠️ Disclaimer
**This software is strictly for educational and research purposes.** It is not an FDA-approved medical device. All AI-generated analyses must be reviewed and verified by a licensed medical professional.
