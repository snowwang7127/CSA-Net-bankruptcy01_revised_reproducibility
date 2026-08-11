# Data preparation

The public datasets are intentionally not bundled in this repository. Download them from the UCI Machine Learning Repository and place the extracted files in the exact layout below.

```text
data/raw/
├── polish/
│   ├── 1year.arff
│   ├── 2year.arff
│   ├── 3year.arff
│   ├── 4year.arff
│   └── 5year.arff
└── taiwan/
    └── data.csv
```

Sources:

- Polish Companies Bankruptcy Dataset, UCI DOI: `10.24432/C5F600`
- Taiwanese Bankruptcy Prediction Dataset, UCI DOI: `10.24432/C5004D`

SHA-256 checksums of the exact files used in the formal run:

```text
978ce71a4809e964dda43d46a368c27a1a36df1e0b6345f215473ec9c3b12add  data/raw/polish/1year.arff
ec67460055735857b84a73d961193e2b7313147c1b93d900f08400e4071bdb7c  data/raw/polish/2year.arff
662617d2f90bfd17223595e50a0ac7007f9ee7915cfb519dee0422b31dd13ebc  data/raw/polish/3year.arff
ae11434f0823d6208142ac5a4e83b4f3d7bcf4e827b330a798fdd6590bd9f5cb  data/raw/polish/4year.arff
cb3f6f250ac46bd8d18e9a222f489fe8ee3e396fcec18959f5a0ef8e8169b2fc  data/raw/polish/5year.arff
67bf2e7c75490f7ad3f76bbce57d49cdc25967cdab607527b94f944863fa14d8  data/raw/taiwan/data.csv
```

Run `python scripts/verify_data.py` after placing the files.
