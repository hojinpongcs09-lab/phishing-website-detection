"""紀錄並驗證同次訓練產物；SHA-256 用於完整性核對，不是安全簽章。"""
from pathlib import Path
import hashlib
import json
import platform
import importlib.metadata
import uuid

CORE = ('metrics.json', 'splits.csv', 'coefficients.csv', 'search_results.csv', 'model.joblib')

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def write_manifest(output, data, source, config):
    output, data, source = map(Path, (output, data, source))
    manifest = {'schema_version': 1, 'run_id': str(uuid.uuid4()),
                'data_sha256': digest(data), 'source_sha256': digest(source),
                'source_name': source.name, 'config': config,
                'environment': {'python': platform.python_version(),
                    **{name: importlib.metadata.version(name) for name in
                       ('numpy','pandas','scikit-learn','scipy','joblib','matplotlib')}},
                'artifacts': {name: digest(output/name) for name in CORE}}
    (output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')

def verify_run(output, data):
    output = Path(output)
    path = output/'manifest.json'
    if not path.exists():
        raise ValueError(f'{output}: 缺少 manifest，請重新訓練')
    manifest = json.loads(path.read_text())
    if digest(data) != manifest['data_sha256']:
        raise ValueError('資料已變更，不能沿用舊模型或索引')
    for name in CORE:
        path = output/name
        if not path.exists() or digest(path) != manifest['artifacts'].get(name):
            raise ValueError(f'訓練產物不一致：{name}；請重新訓練')
    return manifest

def require_same_splits(left, right):
    import pandas as pd
    def read(folder):
        frame=pd.read_csv(Path(folder)/'splits.csv')
        if frame.row_index.duplicated().any():
            raise ValueError('切分索引重複')
        return frame.sort_values('row_index').reset_index(drop=True)
    if not read(left).equals(read(right)):
        raise ValueError('兩次實驗使用不同資料列切分，不能直接比較')
