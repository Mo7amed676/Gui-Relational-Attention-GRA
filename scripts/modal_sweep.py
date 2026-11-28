"""Layer sweep on Modal (uses the free credit). Put this file in scripts folder next to 16_patching.py and 17_layer_sweep.py.
Run:  modal run --detach scripts/modal_sweep.py
Results are uploaded to your Hugging Face repo every 15 min (sweep_rows_qwen2_5_vl_7b.jsonl)."""
import os, glob, json, time, zipfile, threading, subprocess, pathlib
import modal

HF_TOKEN = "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"
GPU = "T4:2"         # two T4 (16 GB each): the model is split across them (device_map=balanced)
HERE = pathlib.Path(__file__).resolve().parent

app = modal.App("gui-layer-sweep")
cache = modal.Volume.from_name("hf-cache", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "torchvision", "transformers==4.51.3", "accelerate", "pillow", "numpy", "pandas",
                 "huggingface_hub")
    .env({"HF_HUB_DISABLE_XET": "1", "HF_HOME": "/cache/hf"})
    .add_local_file(str(HERE / "16_patching.py"), "/root/code/16_patching.py")
    .add_local_file(str(HERE / "17_layer_sweep.py"), "/root/code/17_layer_sweep.py")
)

SEL_REMOTE = "patch_rows_qwen2_5_vl_7b.jsonl"
SWP_REMOTE = "sweep_rows_qwen2_5_vl_7b.jsonl"


@app.function(image=image, gpu=GPU, timeout=8 * 3600, volumes={"/cache": cache})
def run(ordinal_items: int = 30):
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi(token=HF_TOKEN)
    repo = api.whoami()["name"] + "/gui-attention-outputs"

    def down(remote, local):
        try:
            p = hf_hub_download(repo, remote, repo_type="dataset", token=HF_TOKEN, force_download=True)
            os.makedirs(os.path.dirname(local), exist_ok=True)
            open(local, "wb").write(open(p, "rb").read())
            print("[hf] downloaded", remote, flush=True)
            return True
        except Exception as e:
            print("[hf] nothing to download for", remote, type(e).__name__, flush=True)
            return False

    def up(remote, local):
        try:
            api.upload_file(path_or_fileobj=local, path_in_repo=remote, repo_id=repo, repo_type="dataset")
            print("[hf] uploaded", remote, flush=True)
        except Exception as e:
            print("[hf] upload failed", type(e).__name__, str(e)[:200], flush=True)

    print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip(), flush=True)

    # data
    if not down("gp_data.zip", "/tmp/gp_data.zip"):
        raise SystemExit("gp_data.zip is not in your HF repo: run upload_gp_data.py on the laptop first")
    zipfile.ZipFile("/tmp/gp_data.zip").extractall("/tmp/gp")
    items = glob.glob("/tmp/gp/**/items.jsonl", recursive=True)
    if not items:
        raise SystemExit("items.jsonl not found inside gp_data.zip")
    ITEMS = items[0]
    ROOT = os.path.dirname(os.path.dirname(ITEMS))
    first = json.loads(open(ITEMS, encoding="utf-8").readline())
    if not os.path.exists(os.path.join(ROOT, first["image_path"])):
        print("image NOT found:", os.path.join(ROOT, first["image_path"]), os.listdir("/tmp/gp")[:20])
        raise SystemExit("image path mismatch")
    print("data OK:", ITEMS, flush=True)

    SEL, SWP = "/tmp/patch/patch_rows.jsonl", "/tmp/sweep/sweep_rows.jsonl"
    if not down(SEL_REMOTE, SEL):
        raise SystemExit("step-10 rows file missing in HF repo")
    os.makedirs("/tmp/sweep", exist_ok=True)
    down(SWP_REMOTE, SWP)             # resume if a previous run uploaded partial results

    stop = threading.Event()

    def loop():
        while not stop.wait(900):
            if os.path.exists(SWP):
                up(SWP_REMOTE, SWP)
    threading.Thread(target=loop, daemon=True).start()

    p = subprocess.Popen(["python", "/root/code/17_layer_sweep.py", "--items", ITEMS, "--select_from", SEL,
                          "--out", "/tmp/sweep", "--ordinal_items", str(ordinal_items)],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        print(line.rstrip(), flush=True)
    p.wait()
    stop.set()
    if os.path.exists(SWP):
        up(SWP_REMOTE, SWP)
    cache.commit()
    print("ALL DONE", flush=True)


@app.local_entrypoint()
def main():
    run.remote()