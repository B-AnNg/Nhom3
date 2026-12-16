"""Kiểm tra tệp đầu ra trên Kaggle thật. Không sinh hay bổ sung số liệu giả.

python validate_deliverables.py
"""
from __future__ import annotations
import json
import argparse
import sys
from pathlib import Path

import pandas as pd

from src.train_classical import MODEL_NAMES, model_slug
from src.experiment_data import read_experiment

ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / 'outputs'
DATA = ROOT / 'data'
MODELS = ROOT / 'models'
EXPECTED = MODEL_NAMES + ['MobileNetV2']


def validate(base=ROOT):
    ROOT = Path(base).resolve()
    OUTPUTS, DATA, MODELS = (ROOT / directory for directory in ('outputs', 'data', 'models'))
    checks = {}
    def add(name, ok, details=''):
        checks[name] = {'status': 'PASS' if ok else 'MISSING', 'details': details}
    meta = DATA / 'data_info.json'
    info = json.loads(meta.read_text(encoding='utf-8')) if meta.exists() else None
    add('dataset_manifest', bool(info) and (DATA / 'splits.csv').is_file(),
        'Chạy python -m src.prepare với đường dẫn ảnh Kaggle thật.')
    if info and (DATA / 'splits.csv').exists():
        signature = info.get('data_signature_sha256')
        try:
            df, _ = read_experiment(ROOT)
            counts = df['split'].value_counts().to_dict()
            add('stratified_splits', counts == info.get('split_counts'), str(counts))
        except (ValueError, KeyError, OSError) as error:
            add('stratified_splits', False, str(error))
    else:
        signature = None
        add('stratified_splits', False)

    add('eda', all((OUTPUTS / 'eda' / x).exists() for x in
        ['class_counts.png', 'sample_grid.png', 'image_sizes.png', 'rgb_hsv_histograms.png']))
    rp = OUTPUTS / 'results_all.csv'
    result = pd.read_csv(rp) if rp.exists() else pd.DataFrame()
    names = set(result['model']) if 'model' in result else set()
    exact_models = names in (set(EXPECTED), set(EXPECTED) | {'MobileNet tinh chỉnh'}) and result['model'].is_unique
    all_cols = {'accuracy', 'precision_macro', 'recall_macro', 'f1_macro',
                'precision_weighted', 'recall_weighted', 'f1_weighted',
                'val_f1_macro', 'data_signature_sha256'}
    signature_valid = bool(signature) and all_cols.issubset(result.columns) and (
        result['data_signature_sha256'].eq(signature).all())
    add('results_13_models', bool(exact_models and signature_valid),
        f"Có {len(names & set(EXPECTED))}/13 mô hình nền; tất cả phải thuộc cùng một split.")
    missing_model_files = [f'{model_slug(m)}.joblib' for m in MODEL_NAMES
                           if not (MODELS / f'{model_slug(m)}.joblib').is_file()]
    add('classical_checkpoints', not missing_model_files,
        ', '.join(missing_model_files) if missing_model_files else '12 checkpoint ML')
    add('mobilenet_checkpoint', (MODELS / 'mobilenetv2_best.pt').exists())
    best_file = MODELS / 'best_model.json'
    best = json.loads(best_file.read_text(encoding='utf-8')) if best_file.is_file() else {}
    add('best_model', bool(best.get('checkpoint') and (ROOT / best['checkpoint']).is_file()
                           and best.get('model') in names
                           and best.get('data_signature_sha256') == signature))
    add('confusion_matrices', all((OUTPUTS / 'confusion_matrices' / f'{model_slug(m)}.png').exists()
                                  for m in EXPECTED))
    add('error_analysis', all((OUTPUTS / 'predictions' / f'{model_slug(m)}_test_errors.csv').exists()
                              for m in EXPECTED))
    add('comparison_charts', all((OUTPUTS / name).exists() for name in
                                 ['comparison_accuracy_f1.png','comparison_training_time.png',
                                  'mobilenetv2_curves.png']))
    add('report_chapter_3_4', (ROOT / 'Bao_cao_Chuong_3_4_Binh_An.docx').exists())
    add('report_chapter_1_6', (ROOT / 'Bao_cao_Tong_hop_Chuong_1_den_6.docx').exists())
    add('demo_source', (Path(__file__).resolve().parent / 'app.py').exists())
    passed = sum(v['status'] == 'PASS' for v in checks.values())
    summary = {'ready_for_experiment_report': passed == len(checks),
               'checks_passed': passed, 'checks_total': len(checks), 'checks': checks}
    OUTPUTS.mkdir(exist_ok=True)
    (OUTPUTS / 'kiem_tra_ban_giao.json').write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    for name, val in checks.items():
        print(f"[{val['status']}] {name}: {val['details']}")
    print(f'\nĐạt {passed}/{len(checks)} điều kiện; kiểm tra tại outputs/kiem_tra_ban_giao.json.')
    if passed != len(checks):
        print('CHƯA ĐỦ ĐIỀU KIỆN NỘP KẾT QUẢ THỰC NGHIỆM. Bổ sung các mục MISSING.')
    return summary

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--project-dir', default=ROOT)
    result = validate(parser.parse_args().project_dir)
    sys.exit(0 if result['ready_for_experiment_report'] else 1)
