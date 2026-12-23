"""Verify SHA-256 digests of all workflow experimental records and recompute S4 statistics."""
from hashlib import sha256
from pathlib import Path
import subprocess
import sys


def main() -> None:
    base = Path(__file__).resolve().parent
    sums_path = base / "SHA256SUMS"
    lines = [line for line in sums_path.read_text("utf-8").splitlines() if line.strip()]
    for line in lines:
        digest, name = line.split("  ", 1)
        target = (base / name).resolve()
        if not target.is_relative_to(base) or not target.is_file():
            raise SystemExit(f"Missing or invalid path in SHA256SUMS: {name}")
        actual = sha256(target.read_bytes()).hexdigest()
        if actual != digest:
            raise SystemExit(f"SHA-256 mismatch for {name}: expected {digest}, got {actual}")
    print(f"Verified {len(lines)} entries in experiments/SHA256SUMS.")
    subprocess.run(
        [sys.executable, "-B", str(base / "supplement" / "S1-S4" / "generate.py")],
        cwd=base / "supplement",
        check=True,
    )


if __name__ == "__main__":
    main()
