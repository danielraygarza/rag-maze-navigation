"""Execute the notebook with this interpreter in a fresh kernel.

No global kernelspec installation is needed. The temporary spec and Jupyter
runtime/cache files stay inside the repository. Requires local socket access.
"""

import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory


def main():
    root = Path(__file__).resolve().parent
    state = root / ".jupyter"
    state.mkdir(exist_ok=True)
    os.environ.setdefault("JUPYTER_RUNTIME_DIR", str(state / "runtime"))
    os.environ.setdefault("IPYTHONDIR", str(state / "ipython"))
    os.environ.setdefault("MPLCONFIGDIR", str(root / ".cache" / "matplotlib"))
    os.environ.setdefault("MPLBACKEND", "Agg")
    import nbformat
    from nbclient import NotebookClient
    from jupyter_client.kernelspec import KernelSpecManager

    with TemporaryDirectory(dir=root, prefix=".kernel-") as directory:
        spec = Path(directory) / "comp647"
        spec.mkdir()
        (spec / "kernel.json").write_text(json.dumps({
            "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
            "display_name": "COMP647 Stage 1", "language": "python",
        }))
        manager = KernelSpecManager(kernel_dirs=[directory], ensure_native_kernel=False)
        notebook = nbformat.read(root / "maze_navigation.ipynb", as_version=4)
        client = NotebookClient(notebook, timeout=120, kernel_name="comp647",
                                resources={"metadata": {"path": str(root)}})
        client.create_kernel_manager()
        client.km.kernel_spec_manager = manager
        client.execute()
        nbformat.write(notebook, root / "maze_navigation.ipynb")
    print("Executed maze_navigation.ipynb in a fresh kernel:", sys.executable)


if __name__ == "__main__":
    main()
