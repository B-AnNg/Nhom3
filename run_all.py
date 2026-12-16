"""Lệnh chạy trọn phần Bình An trên dữ liệu Kaggle THẬT.

python run_all.py --data-dir "path/to/Kaggle/archive"
python run_all.py --classes all     # tự tải qua kagglehub (cần Internet)
"""
from __future__ import annotations
import argparse
from datetime import datetime
import json
import platform
import sys
from pathlib import Path
from importlib.metadata import version, PackageNotFoundError

from src.prepare import prepare, DEFAULT_CLASSES
from src.train_classical import train as train_classical, MODEL_NAMES
from src.evaluation import compare
from src.export_report import make_report
from src.eda import make_eda
from src.export_full_report import generate as generate_full_report


def main():
    parser = argparse.ArgumentParser(description='Huấn luyện đủ 13 mô hình trên Kaggle ')
    parser.add_argument('--data-dir', default=None, help='Bỏ trống để kagglehub tự tải ảnh thật')
    parser.add_argument('--output-dir', help='Thư mục trống cho lần chạy mới (mặc định runs/<thời điểm>)')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--classes', default=','.join(DEFAULT_CLASSES), help='10 nhãn mặc định hoặc all=36')
    parser.add_argument('--search-iter', type=int, default=3)
    parser.add_argument('--folds', type=int, default=3)
    parser.add_argument('--jobs', type=int, default=2)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--fine-tune-epochs', type=int, default=5)
    parser.add_argument('--batch-size', type=int, default=24)
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--skip-mobile', action='store_true', help='Chỉ kiểm thử 12 ML, chưa hoàn chỉnh 13 model')
    parser.add_argument('--skip-refined', action='store_true', help='Chỉ chạy 13 mô hình nền')
    parser.add_argument('--skip-v3', action='store_true', help='Phần tinh chỉnh chỉ thử các góc nhìn MobileNetV2')
    args = parser.parse_args()
    base = (Path(args.output_dir) if args.output_dir else Path('runs') / datetime.now().strftime('%Y%m%d-%H%M%S')).resolve()
    if base.exists() and (not base.is_dir() or any(base.iterdir())):
        parser.error(f'Thư mục đầu ra phải trống: {base}')
    data_dir = args.data_dir
    if data_dir is None:
        import kagglehub
        print('Đang tải ảnh gốc từ Kaggle...', flush=True)
        data_dir = kagglehub.dataset_download('kritikseth/fruit-and-vegetable-image-recognition')
    print('DATASET:', data_dir)
    prepare(data_dir=data_dir, output_dir=str(base), classes=args.classes, seed=args.seed)
    make_eda(base)
    pkg_version = {}
    for pkg in ['numpy', 'pandas', 'scikit-learn', 'scikit-image', 'xgboost',
                'lightgbm', 'torch', 'torchvision', 'Pillow']:
        try:
            pkg_version[pkg] = version(pkg)
        except PackageNotFoundError:
            pkg_version[pkg] = 'missing'
    (base / 'outputs').mkdir(exist_ok=True)
    (base / 'outputs' / 'environment.json').write_text(
        json.dumps({'python': sys.version, 'platform': platform.platform(),
                    'packages': pkg_version}, ensure_ascii=False, indent=2), encoding='utf-8')
    train_classical(base, args.search_iter, args.folds, args.jobs)
    if not args.skip_mobile:
        from src.train_mobilenet import train as train_mobile
        train_mobile(base, epochs=args.epochs, fine_tune_epochs=args.fine_tune_epochs,
                     batch_size=args.batch_size, workers=args.workers)
        if not args.skip_refined:
            from src.improve_mobile import improvement
            improvement(base, batch_size=max(1, args.batch_size // 2), workers=args.workers, use_v3=not args.skip_v3)
    result = compare(base)
    make_report(base)
    generate_full_report(base)
    achieved = set(result['model'])
    missing = (set(MODEL_NAMES) | (set() if args.skip_mobile else {'MobileNetV2'})) - achieved
    if missing:
        print('\nCHƯA ĐỦ 13 MÔ HÌNH:', ', '.join(sorted(missing)))
        print('Không được dùng bản kết quả này để kết luận đủ 13 thuật toán.')
        raise SystemExit(2)
    from validate_deliverables import validate
    checks = validate(base)
    if args.skip_mobile:
        print(f'Đã hoàn tất 12 mô hình cổ điển tại {base}.')
        return
    if not checks['ready_for_experiment_report']:
        print('Một số minh chứng vẫn thiếu. Xem outputs/kiem_tra_ban_giao.json.')
        raise SystemExit(3)
    print(f'\nĐã hoàn tất {len(achieved)} cấu hình tại {base}.')


if __name__ == '__main__':
    main()
