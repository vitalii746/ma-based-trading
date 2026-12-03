"""Verify the checked-in research source against its integrity manifest."""
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
manifest = json.loads((root / "docs/source-code-manifest.json").read_text())
for path, expected in manifest.items():
    data = (root / path).read_bytes()
    actual = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
    if actual != expected:
        raise SystemExit(f"Source mismatch: {path}")
print(f"Verified {len(manifest)} research Python files.")
