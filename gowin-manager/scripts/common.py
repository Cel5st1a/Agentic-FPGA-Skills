import argparse
import hashlib
import json
import sys
from pathlib import Path

SKILLS = Path(__file__).resolve().parents[2]
ROOT = SKILLS.parents[1]
HOST = SKILLS / "board-host-io"
sys.path.insert(0, str(HOST / "scripts"))
sys.path.insert(0, str(SKILLS / "scripts"))
PROFILE = SKILLS / "board-profiles/TangMega138K/board_profile.yaml"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


def board_arg():
    parser = argparse.ArgumentParser()
    parser.add_argument("--board", required=True, type=Path)
    return parser.parse_args().board.resolve()


