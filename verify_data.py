from __future__ import annotations
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = {
    'data/raw/polish/1year.arff': '978ce71a4809e964dda43d46a368c27a1a36df1e0b6345f215473ec9c3b12add',
    'data/raw/polish/2year.arff': 'ec67460055735857b84a73d961193e2b7313147c1b93d900f08400e4071bdb7c',
    'data/raw/polish/3year.arff': '662617d2f90bfd17223595e50a0ac7007f9ee7915cfb519dee0422b31dd13ebc',
    'data/raw/polish/4year.arff': 'ae11434f0823d6208142ac5a4e83b4f3d7bcf4e827b330a798fdd6590bd9f5cb',
    'data/raw/polish/5year.arff': 'cb3f6f250ac46bd8d18e9a222f489fe8ee3e396fcec18959f5a0ef8e8169b2fc',
    'data/raw/taiwan/data.csv': '67bf2e7c75490f7ad3f76bbce57d49cdc25967cdab607527b94f944863fa14d8',
}

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

failed = False
for rel, expected in EXPECTED.items():
    path = ROOT / rel
    if not path.exists():
        print(f'MISSING  {rel}')
        failed = True
        continue
    actual = sha256(path)
    ok = actual == expected
    print(f'{"OK" if ok else "MISMATCH"}  {rel}')
    if not ok:
        print(f'  expected {expected}\n  actual   {actual}')
        failed = True
raise SystemExit(1 if failed else 0)
