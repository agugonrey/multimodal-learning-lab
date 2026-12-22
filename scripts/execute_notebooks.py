"""Execute notebooks in the current environment and keep source paths stable."""

import argparse
from pathlib import Path
import tempfile
import sys

from jupyter_client.kernelspec import KernelSpecManager
import nbformat
from nbclient import NotebookClient
import json


def execute_in_process(notebook, root):
    """Execute plain Python cells when a host cannot start local ZMQ kernels.

    This explicitly records its execution mode; it is not a Jupyter-kernel test.
    Each notebook gets a fresh namespace. Our notebooks use no magics or shell cells.
    """
    import base64
    import contextlib
    import io
    import os
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    namespace = {"__name__": "__main__"}
    previous = Path.cwd()
    original_show = plt.show
    count = 0
    try:
        os.chdir(root)
        for cell in notebook.cells:
            if cell.cell_type != "code":
                continue
            count += 1
            figures = []
            def show(*args, **kwargs):
                for number in plt.get_fignums():
                    buffer = io.BytesIO()
                    plt.figure(number).savefig(buffer, format="png", bbox_inches="tight")
                    figures.append(base64.b64encode(buffer.getvalue()).decode("ascii"))
                plt.close("all")
            plt.show = show
            stdout, stderr = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                exec(compile(cell.source, f"notebook-cell-{count}", "exec"), namespace)
            cell.execution_count = count
            cell.outputs = []
            for name, buffer in (("stdout", stdout), ("stderr", stderr)):
                if buffer.getvalue():
                    cell.outputs.append(nbformat.v4.new_output("stream", name=name, text=buffer.getvalue()))
            for encoded in figures:
                cell.outputs.append(nbformat.v4.new_output("display_data", data={"image/png": encoded}, metadata={}))
        notebook.metadata["execution_mode"] = "in_process_plain_python"
    finally:
        plt.show = original_show
        plt.close("all")
        os.chdir(previous)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pattern", default="*.ipynb")
    parser.add_argument("--in-process", action="store_true", help="Execute plain Python cells without starting a ZMQ kernel")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = root / "outputs" / "executed"
    output.mkdir(parents=True, exist_ok=True)
    if args.in_process:
        for path in sorted((root / "notebooks").glob(args.pattern)):
            notebook = nbformat.read(path, as_version=4)
            execute_in_process(notebook, root)
            nbformat.validate(notebook)
            nbformat.write(notebook, output / path.name)
            print(f"Executed {path.name} (in-process)", flush=True)
        return
    # Register a temporary kernel pointing at this exact Python, not an unrelated
    # global 'python3' kernel. Notebook execution uses this spec only for this run.
    with tempfile.TemporaryDirectory(prefix="multimodal-kernel-") as temporary:
        kernel_dir = Path(temporary) / "multimodal-lab"
        kernel_dir.mkdir()
        (kernel_dir / "kernel.json").write_text(json.dumps({
            "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
            "display_name": "Multimodal Learning Lab", "language": "python"
        }))
        manager = KernelSpecManager(kernel_dirs=[temporary])
        from jupyter_client.manager import KernelManager
        for path in sorted((root / "notebooks").glob(args.pattern)):
            notebook = nbformat.read(path, as_version=4)
            kernel = KernelManager(kernel_name="multimodal-lab", kernel_spec_manager=manager)
            client = NotebookClient(notebook, timeout=240, kernel_name="multimodal-lab", km=kernel,
                                    resources={"metadata": {"path": str(root)}})
            client.execute(cleanup_kc=True)
            nbformat.write(notebook, output / path.name)
            print(f"Executed {path.name}", flush=True)


if __name__ == "__main__":
    main()
