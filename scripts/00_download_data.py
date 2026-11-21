"""Download GUI-Primitives (screenshots included) into data/gui-primitives. Never commit it."""
from huggingface_hub import snapshot_download

path = snapshot_download(repo_id="kagnlp/gui-primitives", repo_type="dataset",
                         local_dir="data/gui-primitives")
print("downloaded to", path)
