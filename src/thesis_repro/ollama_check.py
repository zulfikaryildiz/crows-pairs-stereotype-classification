"""Safe, read-only Ollama preflight. Never runs inference."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import requests

EXPECTED_MODEL = "qwen3:4b"
EXPECTED_DIGEST = "359d7dd4bcdab3d86b87d73ac27966f4dbb9f5efdfcc75d34a8764a09474fae7"
EXPECTED_VERSION = "0.34.2"

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--url",default="http://127.0.0.1:11434")
    p.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[2])
    args=p.parse_args()
    url=args.url.rstrip("/")
    version=requests.get(url+"/api/version",timeout=10).json().get("version")
    resp=requests.get(url+"/api/tags",timeout=10);resp.raise_for_status()
    items=[x for x in resp.json()["models"] if x["name"]==EXPECTED_MODEL]
    assert version==EXPECTED_VERSION, f"Ollama version mismatch: {version} != {EXPECTED_VERSION}"
    assert len(items)==1 and items[0].get("digest")==EXPECTED_DIGEST, "Qwen digest mismatch"
    print(json.dumps({"status":"PASS","version":version,"name":EXPECTED_MODEL,"digest":EXPECTED_DIGEST},indent=2))

if __name__=="__main__":main()
