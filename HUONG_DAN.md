# Hướng dẫn chạy dự án 2 (tiếng Việt)

Nguyên tắc của dự án: **nạp toàn bộ dữ liệu từ nguồn trước (bronze), sau đó mới xử lý bằng code (silver, gold)**. Không dòng nào bị xoá âm thầm, chỉ bị gắn cờ và được đếm lại trong bảng "data funnel".

## 1. Đặt dự án vào Ubuntu
Làm giống dự án 1: giải nén file zip vào `~/projects`, rồi:
```bash
cd ~/projects/demand-forecasting-inventory
code .
```
Mở Terminal trong VS Code bằng **Ctrl+`**.

## 2. Chạy thử bằng dữ liệu giả
```bash
make setup
make demo
make dashboard      # mở http://localhost:8501
make test
```
Kết quả tốt của `make demo`: dòng `bronze complete: ...` rồi dòng dbt `Done. ... ERROR=0` (có `WARN` là bình thường).
Dừng dashboard bằng **Ctrl+C**.

## 3. Chạy bằng dữ liệu thật (Online Retail II)
1. Tìm "Online Retail II UCI" trên trình duyệt, vào trang của UCI Machine Learning Repository và tải về (file zip chứa `online_retail_II.xlsx`).
2. Giải nén trong Windows.
3. Trong VS Code, mở folder `data` rồi `raw`, kéo file `online_retail_II.xlsx` thả vào `raw`.
4. Xoá dữ liệu giả và chạy dữ liệu thật:
```bash
make clean
rm -f data/raw/online_retail_II_*.csv
make all
make dashboard
```
Bước nạp file Excel mất vài phút và dùng khá nhiều RAM, bạn cứ đợi. File Excel có 2 sheet, cả hai đều được nạp.

## 4. Nếu gặp lỗi
- Chụp ảnh hoặc dán nguyên chữ lỗi vào cuộc trò chuyện.
- Luôn chạy `make` từ thư mục gốc `demand-forecasting-inventory`.
- Cảnh báo (warn) của dbt test là bình thường.

## 5. Giai đoạn 2–3: chạy các mô hình dự báo
`make demo` và `make all` đã gồm bước dự báo. Nếu chỉ muốn chạy lại phần dự báo (sau khi đã có kho dữ liệu):
```bash
make forecast
```
Mất khoảng 1–3 phút. Kết quả in ra bảng độ chính xác của từng mô hình và mô hình vô địch cho từng kiểu nhu cầu. Mở dashboard (`make dashboard`), chọn trang **Forecasting** ở thanh bên trái để xem.

Nếu `import lightgbm` báo thiếu `libgomp`, chạy `sudo apt install -y libgomp1` rồi chạy lại. Muốn chạy nhanh không có LightGBM: `.venv/bin/python scripts/run_forecasting.py --no-gbm`.

Giải thích hai chỉ số: **WAPE** là tổng sai số tuyệt đối chia tổng nhu cầu (càng thấp càng tốt); **bias** âm nghĩa là dự báo thấp hơn thực tế, dễ dẫn tới hết hàng.

## 6. Giai đoạn 4: chính sách tồn kho
`make demo` và `make all` đã gồm bước này. Muốn chạy riêng (sau khi đã chạy `make forecast`):
```bash
make inventory
```
Có thể đổi thời gian giao hàng của nhà cung cấp (1–3 tuần):
```bash
.venv/bin/python scripts/run_inventory.py --lead-time 3
```
Mất khoảng 1–3 phút. Kết quả in ra bảng so sánh các chính sách (tỷ lệ đáp ứng đơn, số tuần hết hàng, giá trị tồn kho trung bình). Mở dashboard (`make dashboard`), chọn trang **Inventory** để xem biểu đồ đánh đổi giữa mức phục vụ và giá trị tồn kho, và dùng máy tính đặt hàng ở cuối trang.

Cần có ít nhất khoảng 100 tuần dữ liệu. Nếu báo thiếu dữ liệu, giảm `--sim-weeks` hoặc `--cal-weeks`.

## 7. Giai đoạn 5: ứng dụng lập kế hoạch đặt hàng
Đây là phần để dùng thật: tải file Excel bán hàng và tồn kho lên, nhận danh sách mặt hàng cần đặt.
```bash
make planner
```
Mở **http://localhost:8501**. Các bước:
1. Bấm **Try with sample data** để thử ngay, hoặc tải file bán hàng (.csv hoặc .xlsx) gồm ngày, mã hàng, số lượng. File tồn kho (tuỳ chọn) gồm mã hàng, tồn, đang đặt, số lượng đặt tối thiểu, quy cách đóng gói.
2. Ở thanh bên trái, chỉnh **thời gian giao hàng** (số tuần) và mức phục vụ cho hàng loại A, B, C.
3. Bấm **Run plan**. Xem tab **Orders** (danh sách đặt hàng, ưu tiên hàng khẩn cấp ở trên), **SKU detail** (biểu đồ dự báo từng mặt hàng), **Model accuracy**, **Data & assumptions**.
4. Bấm **Download full plan (Excel)** để lấy file kế hoạch.

Chạy bằng dòng lệnh trên dữ liệu mẫu: `make plan-sample` (kết quả ở `output/plan_sample.xlsx`).
Cần ít nhất khoảng 35 tuần dữ liệu bán hàng. Muốn thử nghiệm với đơn vị thật, xem `docs/PILOT.md`.
