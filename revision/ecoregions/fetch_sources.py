"""Download the EPA Missouri Level III boundaries used for regional comparisons."""
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

if __name__ == "__main__":
    sources = Path(__file__).resolve().parent / "sources"
    for item in json.loads((sources / "source_provenance.json").read_text())["files"]:
        with urlopen(item["url"], timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != item["sha256"]:
            raise ValueError(f"Source differs from the recorded version: {item['file']}")
        (sources / item["file"]).write_bytes(data)
