import subprocess, sys
import modal

app = modal.App("anumana")

# The machine image: Python + the three packages, plus a copy of this repo.
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "numpy", "tokenizers")
    .add_local_dir(".", remote_path="/root/anumana",
                   ignore=[".venv", ".git", "data", "logs*", "checkpoints*", "*.pt"])
)

# A persistent disk so logs and checkpoints survive after the container exits.
runs = modal.Volume.from_name("anumana-runs", create_if_missing=True)

@app.function(image=image, gpu="A100", cpu=4, timeout=4 * 3600, volumes={"/runs": runs})
def train(args: str, run: str):
    cmd = [sys.executable, "train.py", *args.split(),
           "--log-dir", f"/runs/{run}/logs", "--ckpt-dir", f"/runs/{run}/checkpoints"]
    subprocess.run(cmd, cwd="/root/anumana", check=True)
    runs.commit()

@app.local_entrypoint()
def main(args: str = "--task toy --steps 200 --batch 32 --arms grounded --seeds 0", run: str = "scratch"):
    train.remote(args, run)