"""Execute all notebook cells using this Python environment, keeping Jupyter files local."""

import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache" / "jupyter"
kernel = CACHE / "kernels" / "python3"
kernel.mkdir(parents=True, exist_ok=True)
(kernel / "kernel.json").write_text(json.dumps({
    "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
    "display_name": "Python 3 (midterm_project)", "language": "python",
}), encoding="utf-8")
os.environ["JUPYTER_PATH"] = str(CACHE)
os.environ["JUPYTER_RUNTIME_DIR"] = str(CACHE / "runtime")
os.environ["IPYTHONDIR"] = str(CACHE / "ipython")
os.environ["MPLCONFIGDIR"] = str(ROOT / ".cache" / "matplotlib")

import nbformat
from nbclient import NotebookClient

notebook = nbformat.read(ROOT / "notebook.ipynb", as_version=4)
client = NotebookClient(notebook, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}})
client.execute()
nbformat.write(notebook, ROOT / "notebook.ipynb")
print(f"Executed {sum(cell.cell_type == 'code' for cell in notebook.cells)} code cells without errors.")
