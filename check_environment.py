from __future__ import annotations
import importlib
import importlib.metadata as md
import sys

packages = [
    ('numpy','numpy'), ('pandas','pandas'), ('scipy','scipy'), ('sklearn','scikit-learn'),
    ('imblearn','imbalanced-learn'), ('xgboost','xgboost'), ('lightgbm','lightgbm'),
    ('shap','shap'), ('pytorch_tabnet','pytorch-tabnet'), ('rtdl_revisiting_models','rtdl-revisiting-models'),
    ('torch','torch'), ('joblib','joblib'), ('psutil','psutil'), ('yaml','PyYAML'),
]
print('Python:', sys.version.split()[0])
missing=[]
for module, dist in packages:
    try:
        importlib.import_module(module)
        try: version=md.version(dist)
        except md.PackageNotFoundError: version='installed'
        print(f'OK      {dist} {version}')
    except Exception as exc:
        print(f'MISSING {dist}: {exc}')
        missing.append(dist)
raise SystemExit(1 if missing else 0)
