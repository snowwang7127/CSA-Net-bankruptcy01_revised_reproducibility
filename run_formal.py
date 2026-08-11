from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from csa_formal.formal_runner import run_nested


parser = argparse.ArgumentParser()
parser.add_argument("--datasets", nargs="*")
parser.add_argument("--models", nargs="*")
parser.add_argument("--outer-fold-limit", type=int)
parser.add_argument("--candidate-limit", type=int)
parser.add_argument("--run-name", default="formal_v1")
args = parser.parse_args()

run_dir = ROOT / "runs" / args.run_name
run_dir.mkdir(parents=True, exist_ok=True)
handlers = [logging.StreamHandler(sys.stdout), logging.FileHandler(run_dir / "execution.log", encoding="utf-8")]
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s", handlers=handlers)
run_nested(ROOT / "config.yaml", run_dir, args.datasets, args.models,
           args.outer_fold_limit, args.candidate_limit)
