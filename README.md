# ICMR QA

Chạy từ thư mục repo với Python 3.10+. Cài thư viện bằng `python -m pip install -r requirements.txt`.

## Cấu hình Vilao

- `VILAO_API_KEY` là API key cá nhân. `VILAO_BASE_URL` mặc định là `https://api.vilao.ai/v1`, gọi endpoint `POST /chat/completions`.
- Bật model `GENERATOR` trong `model.py` cho **P1–P3** (mặc định của repo: `vgpt/gpt-6.2-sol`). Khi nhận checkpoint, dùng đúng model đã tạo ra nó. Bật thêm `chib/deepseek-v4.1-flash` nếu dùng `--verify` để chạy **P1–P6**.
- Đặt `HF_TOKEN` nếu cần quyền tải [SEA1000](https://huggingface.co/datasets/HuyNgo/SEA1000). Cả nhóm dùng cùng phiên bản dữ liệu và seed mặc định `42`.

## Chọn cờ phân công

| Người | Lô | Cờ |
| --- | --- | --- |
| HuyPham | 1 | `--huypham` |
| HuyNguyen | 2 | `--huynguyen` |
| ToanPham | 3 | `--toanpham` |
| HungHoang | 4 | `--hunghoang` |

## Chạy nền

**Linux / macOS**

```bash
export VILAO_API_KEY='YOUR_API_KEY'
export VILAO_BASE_URL='https://api.vilao.ai/v1'
nohup python -u generate.py run --huypham --concurrency 6 --skip-existing > huypham.log 2>&1 &
tail -f huypham.log
```

**Windows PowerShell**

```powershell
$env:VILAO_API_KEY = 'YOUR_API_KEY'
$env:VILAO_BASE_URL = 'https://api.vilao.ai/v1'

# Mặc định: 3 prompt × 2 entity, bỏ qua entity đã hoàn tất.
Start-Process python -ArgumentList '-u','generate.py','run','--huypham','--concurrency','6','--skip-existing' `
  -WindowStyle Hidden -RedirectStandardOutput 'huypham.log' -RedirectStandardError 'huypham.err.log'
Get-Content -Wait huypham.log
```

`Ctrl+C` trong `Get-Content` chỉ dừng xem log, không dừng worker chạy nền. Để chạy trực tiếp và dừng an toàn bằng `Ctrl+C`, dùng `python -u generate.py run --huypham --concurrency 6 --skip-existing` **thay cho** `Start-Process`.

Thay `--huypham` và tên log theo người chạy. Thêm `--verify` sau cờ phân công để xác minh. Mỗi entity có 3 ảnh, cần 9 lượt sinh và tối đa 9 lượt xác minh, chưa tính thử lại.

Mặc định mỗi worker chạy tối đa **6 request cùng lúc**: 2 entity, mỗi entity chạy song song P1/P2/P3. Khi một entity xong, worker chuyển sang entity kế tiếp ngay. Từng prompt vẫn xử lý ảnh theo thứ tự và chỉ dùng lịch sử mục tiêu của entity hiện tại.

Dùng `--concurrency N` sau cờ phân công để đặt trần từ 1 đến 6, tính cả xác minh và thử lại. Mức 1–3 chạy một entity mỗi lần, mức 4–6 cho phép hai entity. Nếu gặp HTTP 429, cả worker chờ theo thời gian thử lại. Khi gặp 429 hoặc 3 lần lỗi liên tiếp, worker giảm một nửa trần (tối thiểu 1) rồi tăng lại từng mức sau mỗi 6 lần thành công liên tiếp, không vượt mức đã chọn.

Log ghi thời gian mỗi lần gọi API và cả entity. Trên Windows, xem thêm `huypham.err.log` để biết lý do lỗi, thời gian chờ thử lại và số ảnh phải hoãn. `--attempts` mặc định là 3; `--timeout` mặc định 240 giây cho kết nối hoặc khoảng chờ dữ liệu, không phải giới hạn cho cả entity.

## Dừng và tiếp tục

Mỗi lần log hiện `saved`, kết quả của một ảnh và một prompt đã được ghi vào `runs/worker-NN/checkpoint.sqlite3`. Nhấn **Ctrl+C một lần** và chờ các request đang chạy kết thúc. Nếu tắt cưỡng bức, lần sau có thể phải gọi lại request chưa ghi xong. Không xóa thư mục worker hoặc chạy hai tiến trình cùng lô trên cùng thư mục.

Chạy lại `python -u generate.py run --huypham --concurrency 6 --skip-existing` để tiếp tục, kể cả với checkpoint cũ. Có thể đổi API key, `--concurrency`, `--attempts`, `--timeout` hoặc thêm `--verify`.

`--skip-existing` bật mặc định. Worker bỏ qua entity đã có đủ P1–P3 cho **mọi ảnh**. Với `--verify`, các batch còn phải có kết quả xác minh. Entity dở dang chỉ chạy bù phần thiếu. Nếu P2 hoặc P3 lỗi, các ảnh sau của riêng prompt đó sẽ chờ lần chạy tiếp để tránh trùng mục tiêu.

Dùng cùng phiên bản dữ liệu khi chạy tiếp. Nếu cần đối chiếu lại ảnh và KB của cả các entity đã hoàn tất, dùng `--no-skip-existing`. Lệnh này kiểm tra lại đầu vào, không tạo lại các batch đã lưu.

Khi kết thúc, chương trình xuất `audit.jsonl` và các câu `PASS` vào `pass.jsonl`. Nếu tắt đột ngột, dùng `python generate.py export --huypham` để xuất lại từ SQLite mà không cần dataset hay API key.

## Chuyển máy hoặc bàn giao cùng lô

1. Máy cũ: `python generate.py backup --huypham`. Có thể sao lưu khi đang chạy. Để bàn giao toàn bộ tiến độ, dừng worker rồi sao lưu lần cuối.
2. Gửi file `.sqlite3` mà lệnh in ra trong `runs/backups/`. Git không đồng bộ `runs/`. Không gửi `.env` hay API key. Không chép trực tiếp file SQLite đang được ghi.
3. Máy nhận: dùng cùng dữ liệu, seed, cờ phân công, endpoint, model và prompt. Đặt API key của người nhận rồi chạy `python -u generate.py run --huypham --resume-from "duong-dan-ban-sao.sqlite3"`. Lần sau chỉ cần chạy lại cùng cờ phân công.

Bản sao chỉ bổ sung batch hoặc kết quả xác minh còn thiếu. Nếu hai máy có kết quả khác nhau cho cùng một batch, chương trình hủy toàn bộ lần nhập, không ghi đè. Dùng `--out` khác (đặt trước `run`) để giữ riêng hai bộ kết quả.
