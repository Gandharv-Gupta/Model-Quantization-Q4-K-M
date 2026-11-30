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