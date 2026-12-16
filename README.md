# Phân loại ảnh rau củ quả

Ứng dụng Streamlit nhận một ảnh từ tệp hoặc webcam, xếp hạng các nhãn phù hợp và hiển thị tối đa ba gợi ý. Bản bàn giao dùng 10 lớp gồm táo, chuối, ớt chuông, cà rốt, dưa chuột, xoài, cam, khoai tây, cà chua và dưa hấu. Chế độ “Cần kiểm tra” xuất hiện khi điểm của mô hình tinh chỉnh dưới ngưỡng đã chọn trên validation. Ảnh ngoài 10 lớp vẫn có thể nhận điểm cao.

## Mở trên Windows

Giải nén ZIP. Mở PowerShell trong thư mục chứa `app.py` rồi chạy bằng Python 3.12:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Các checkpoint, kết quả và ảnh minh họa đã có trong gói. Demo dự đoán bằng ảnh của bạn và không cần tải bộ Kaggle để khởi động. Để chạy từ CLI:

```powershell
.\.venv\Scripts\python.exe -X utf8 -m src.predict --image "C:\duong-dan\anh.jpg"
```

## Huấn luyện lại

Tải [ảnh Kaggle gốc](https://www.kaggle.com/datasets/kritikseth/fruit-and-vegetable-image-recognition) và giải nén, hoặc để KaggleHub tải tự động. Cần kết nối Internet để lấy trọng số ImageNet lần đầu. Mở `train.ipynb` để chạy trên Colab.

```powershell
.\.venv\Scripts\python.exe -X utf8 run_all.py --data-dir "C:\du-lieu\archive" --output-dir runs\lan-moi
```

`--output-dir` cần trống. Có thể đổi `--seed` hoặc dùng `--classes all` khi có toàn bộ dữ liệu. Mỗi lần chạy sinh manifest, 12 mô hình truyền thống, MobileNetV2, và cấu hình tinh chỉnh đã chọn trên validation. Dùng `--skip-v3` nếu chỉ muốn thử các góc nhìn của V2, hoặc `--skip-refined` để giới hạn ở 13 mô hình nền.

```powershell
$env:FRUIT_PROJECT_DIR=(Resolve-Path .\runs\lan-moi).Path
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Các công cụ EDA, huấn luyện và thử nghiệm MobileNet hỗ trợ `--data-dir` nếu ảnh gốc đã chuyển chỗ. Thuộc tính `FRUIT_TORCH_THREADS` cho phép điều chỉnh số luồng PyTorch trên CPU, mặc định là 4. Không mở checkpoint joblib từ nguồn lạ.

Nếu đã có checkpoint MobileNetV2 và muốn chấm lại, chạy `python -X utf8 -m src.train_mobilenet --evaluate-only --project-dir runs/lan-moi`. Bước chấm chạy với một tiến trình nạp ảnh.

## Đọc kết quả

| Tệp | Vai trò |
| --- | --- |
| `data/data_info.json`, `data/splits.csv` | Nhãn, SHA-256, nhóm ảnh, phân vùng và chữ ký bộ dữ liệu |
| `outputs/results_all.csv` | Thứ hạng theo Macro F1 validation cùng các điểm test |
| `outputs/improvement.json` | Các cấu hình thử trên validation, kết quả test của cấu hình đã khóa và số ảnh được chấp nhận |
| `outputs/classification_reports/` | Precision, recall và F1 từng lớp |
| `outputs/confusion_matrices/` | Số ảnh bị nhầm giữa từng cặp nhãn |
| `outputs/predictions/` | Nhãn thật, nhãn dự đoán và các gợi ý theo ảnh |
| `models/best_model.json` | Checkpoint mặc định và chữ ký bộ dữ liệu tương ứng |

Ứng dụng thử 12 thuật toán với đặc trưng màu RGB/HSV, cạnh HOG và kết cấu GLCM. MobileNetV2 học chuyển giao từ ImageNet. Phần nâng cấp thử lật ảnh, giữ tỉ lệ khi thay đổi kích thước, thêm đặc trưng MobileNetV3 với đầu logistic, rồi hiệu chỉnh điểm và chọn ngưỡng xem lại trên validation.

`tham_chieu_chia_cu/` lưu thí nghiệm đối chiếu với manifest ban đầu. Hai cách chia có ảnh test khác nhau, nên đọc các so sánh trực tiếp trong từng thư mục. Báo cáo PDF đi kèm giải thích độ chính xác, sự đánh đổi khi yêu cầu xem lại và kế hoạch tăng độ chính xác trên ảnh tự chụp.
