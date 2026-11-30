# Python Version: 3.11.9

# LLM Quantization & Local Inference

A hands-on implementation of **Large Language Model (LLM) quantization and local inference** using [llama.cpp](https://github.com/ggml-org/llama.cpp).

This project demonstrates how to take a pretrained Hugging Face model, convert it into GGUF format, quantize its weights to Q4_K_M, and run inference locally on a CPU-based machine.

The objective is to understand the practical model optimization pipeline and explore how quantization reduces model storage requirements while retaining useful language-generation capabilities.

---

## Overview

Large Language Models often require significant memory and computational resources. Quantization addresses this challenge by representing model weights with fewer bits, reducing memory requirements and making local deployment more accessible.

In this project, we use **TinyLlama 1.1B Chat** as the base model and follow a three-stage pipeline:

1. **Model Conversion:** Convert Hugging Face model weights into GGUF FP16 format.
2. **Model Quantization:** Quantize the FP16 model into Q4_K_M format.
3. **Local Inference:** Load and run the quantized model using llama.cpp.

### Pipeline

```text
Hugging Face Model
TinyLlama 1.1B Chat
        |
        v
  HF Safetensors
        |
        v
  GGUF Conversion
     (FP16)
        |
        v
  GGUF Quantization
     (Q4_K_M)
        |
        v
  Quantized GGUF Model
        |
        v
   llama.cpp Runtime
        |
        v
   Local Text Generation
```

## Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.11 | Automation and scripting |
| PyTorch | Model loading and conversion dependencies |
| Hugging Face Hub | Downloading pretrained models |
| Transformers | Hugging Face model ecosystem |
| llama.cpp | GGUF conversion, quantization and inference |
| CMake | Building llama.cpp |
| MinGW-w64 GCC | C/C++ compilation |
| GGUF | Model storage format |

## Base Model

**Model:** [TinyLlama-1.1B-Chat-v1.0](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0)

TinyLlama is a compact, 1.1-billion-parameter language model designed to provide a lightweight alternative for experimentation and local inference.

The model is downloaded from Hugging Face and used as the starting point for the quantization pipeline.

## Understanding Quantization

Quantization reduces the numerical precision used to represent model weights.

For example:

- FP32 represents weights using 32 bits.
- FP16 represents weights using 16 bits.
- Q8_0 uses an 8-bit quantization format.
- Q4_K_M uses a 4-bit K-quantization scheme with a medium-size configuration.

### Why Q4_K_M?

Q4_K_M is a practical balance between model size and inference quality.

It uses block-based quantization with additional scaling information and a mixed precision strategy. This helps preserve model quality better than simply applying uniform 4-bit quantization to every tensor.

Approximate weight storage requirements:

| Format | Bits per weight | Approx. storage per billion weights |
|---|---:|---:|
| FP32 | 32 | 4 GB |
| FP16 | 16 | 2 GB |
| Q8_0 | 8 | 1 GB |
| Q4_K_M | ~4.5 | ~0.56 GB |

*These are approximate weight-storage estimates. Actual model files also contain metadata, tokenizer information and quantization overhead.*

## Project Structure

```text
Quantization/
│
├── models/
│   ├── tinyllama/                 # Original Hugging Face model
│   ├── tinyllama-f16.gguf         # Converted FP16 model
│   └── tinyllama-q4_k_m.gguf      # Quantized model
│
├── llama.cpp/                     # llama.cpp source repository
│   ├── build/
│   │   └── bin/
│   │       ├── llama-cli.exe
│   │       └── llama-quantize.exe
│   │
│   └── convert_hf_to_gguf.py
│
├── convert_model_to_gguf.py       # HF to GGUF conversion
├── quantize_model.py              # GGUF quantization
├── run_model.py                   # Local inference
│
├── requirements.txt
├── .gitignore
└── README.md
```

## Prerequisites

The project was developed and tested in a Windows environment.

| Requirement | Version / Tool |
|---|---|
| Operating System | Windows |
| Python | 3.11 |
| C/C++ Compiler | MinGW-w64 GCC |
| Build System | CMake |
| Build Utility | MinGW Make |
| Model Runtime | llama.cpp |

A dedicated GPU is not required for the CPU-based workflow.

## Installation & Setup

### 1. Clone the repository

```powershell
git clone https://github.com/ggml-org/llama.cpp.git
```

Place the cloned `llama.cpp` directory inside the project root.

### 2. Create a Python virtual environment

```powershell
py -3.11 -m venv .venv
```

Activate it:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install Python dependencies

Create or use `requirements.txt`:

```text
huggingface_hub
transformers
torch
accelerate
safetensors
sentencepiece
```

Install:

```powershell
pip install -r requirements.txt
```

### 4. Download the pretrained model

Download the TinyLlama model using Hugging Face Hub:

```python
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    local_dir="models/tinyllama"
)
```

### 5. Build llama.cpp

Install the following tools:

- MSYS2 with MinGW-w64 GCC and MinGW Make.
- CMake for Windows.

For the MSYS2 UCRT64 environment, install GCC and Make:

```bash
pacman -S --needed mingw-w64-ucrt-x86_64-gcc
pacman -S --needed mingw-w64-ucrt-x86_64-make
```

Ensure the following directories are available in the Windows PATH:

```text
C:\msys64\ucrt64\bin
C:\Program Files\CMake\bin
```

From the project root, configure the build:

```powershell
cd llama.cpp

cmake -B build -G "MinGW Makefiles" `
  -DCMAKE_MAKE_PROGRAM="C:/msys64/ucrt64/bin/mingw32-make.exe" `
  -DCMAKE_C_COMPILER="C:/msys64/ucrt64/bin/gcc.exe" `
  -DCMAKE_CXX_COMPILER="C:/msys64/ucrt64/bin/g++.exe"
```

Compile:

```powershell
cmake --build build --config Release -j 4
```

The required executables should now be available under:

```text
llama.cpp/build/bin/
```

## Model Conversion

The first stage converts the original Hugging Face model into GGUF format without applying 4-bit quantization.

Create `convert_model_to_gguf.py`:

```python
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent

model_path = ROOT / "models" / "tinyllama"
output_path = ROOT / "models" / "tinyllama-f16.gguf"
converter = ROOT / "llama.cpp" / "convert_hf_to_gguf.py"

command = [
    sys.executable,
    str(converter),
    str(model_path),
    "--outfile", str(output_path),
    "--outtype", "f16"
]

subprocess.run(command, check=True)

print("Conversion completed!")
```

Execute:

```powershell
python -u .\convert_model_to_gguf.py
```

**Output:**

```text
models/tinyllama-f16.gguf
```

The resulting file contains the model in GGUF FP16 format.

## Model Quantization

The second stage converts the FP16 GGUF model into Q4_K_M format.

Create `quantize_model.py`:

```python
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).parent

quantizer = ROOT / "llama.cpp" / "build" / "bin" / "llama-quantize.exe"
input_model = ROOT / "models" / "tinyllama-f16.gguf"
output_model = ROOT / "models" / "tinyllama-q4_k_m.gguf"

env = os.environ.copy()
env["PATH"] = r"C:\msys64\ucrt64\bin" + os.pathsep + env["PATH"]

command = [
    str(quantizer),
    str(input_model),
    str(output_model),
    "Q4_K_M"
]

subprocess.run(command, check=True, env=env)

print("Quantization completed!")
```

Execute:

```powershell
python -u .\quantize_model.py
```

**Output:**

```text
models/tinyllama-q4_k_m.gguf
```

The resulting model is now quantized to Q4_K_M.

## Running Local Inference

The final stage loads the quantized model using llama.cpp and generates text locally.

Create `run_model.py`:

```python
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).parent

llama_cli = ROOT / "llama.cpp" / "build" / "bin" / "llama-cli.exe"
model = ROOT / "models" / "tinyllama-q4_k_m.gguf"

env = os.environ.copy()
env["PATH"] = r"C:\msys64\ucrt64\bin" + os.pathsep + env["PATH"]

command = [
    str(llama_cli),
    "-m", str(model),
    "-p", "Explain artificial intelligence in simple terms.",
    "-n", "150",
    "-c", "2048"
]

subprocess.run(command, check=True, env=env)
```

Execute:

```powershell
python -u .\run_model.py
```

The model will load into memory and generate a response using local CPU inference.

No external inference API is required.

## Running the Complete Workflow

Once the environment and model have been prepared, the three Python scripts can be executed in sequence:

```powershell
python -u .\convert_model_to_gguf.py

python -u .\quantize_model.py

python -u .\run_model.py
```

Each script performs one independent stage of the pipeline.

## Key Learnings

This project provides practical exposure to:

- Understanding pretrained model structures and weight files.
- Working with Hugging Face model repositories.
- Understanding the difference between model conversion and quantization.
- Exploring FP16 and 4-bit model representations.
- Understanding GGUF as a model storage format.
- Building llama.cpp from source using CMake and MinGW.
- Running quantized LLMs locally without relying on cloud inference APIs.
- Automating native executables through Python's `subprocess` module.
- Understanding the trade-offs between model size, memory consumption and inference quality.

## Important Notes

- GGUF is a model format; it is not itself a quantization algorithm.
- Converting a model to GGUF FP16 does not mean that it has been quantized to 4-bit.
- Q4_K_M is a specific quantization type supported by llama.cpp.
- Quantization can introduce some loss in model quality compared with the original higher-precision weights.
- Actual inference speed depends on CPU capabilities, memory bandwidth, available RAM and llama.cpp build configuration.
- The GCC runtime directory is added to the subprocess PATH to ensure that Windows can locate the required runtime DLLs.
- The original model files and generated GGUF files are not included in source control.

## Future Improvements

Potential extensions to this project include:

- Compare FP16, Q8_0, Q5_K_M and Q4_K_M model quality.
- Measure model file sizes before and after quantization.
- Benchmark inference speed and token generation throughput.
- Compare CPU and GPU inference.
- Experiment with other model architectures and parameter sizes.
- Build an interactive local chat interface.
- Expose local inference through a FastAPI endpoint.
- Explore memory usage and context-length trade-offs.

---

## Acknowledgements

- [llama.cpp](https://github.com/ggml-org/llama.cpp) — GGUF conversion, quantization and local inference.
- [Hugging Face](https://huggingface.co/) — Model hosting and Transformers ecosystem.
- [TinyLlama](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0) — Base pretrained model.

---

**Disclaimer:** This repository is an educational implementation intended to demonstrate LLM conversion, quantization and local inference workflows. It is not intended to represent a production-grade model-serving system.