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