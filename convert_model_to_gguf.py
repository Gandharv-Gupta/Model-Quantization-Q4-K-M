import sys
import subprocess
from pathlib import Path

ROOT = Path(__file__).parent

model_path = ROOT / "models" / "tinyllama"
output_path = ROOT / "models" / "tinyllama-f16.gguf"
converter = ROOT / "llama.cpp" / "convert_hf_to_gguf.py"

command = [
    sys.executable,  # Use the current Python interpreter
    str(converter),
    str(model_path),
    "--outfile", str(output_path),
    "--outtype", "f16"
]

subprocess.run(command, check=True)

print("Conversion completed!")