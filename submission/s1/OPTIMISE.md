# S1 · Nhật ký tối ưu (`submission/s1/OPTIMISE.md`)

Môi trường đo: **NVIDIA GeForce RTX 4060 Laptop GPU** (`sm_89`, 8188 MiB), PyTorch `2.15.0+cu132`, `cifar10k.npz` (**10.000 ảnh train và 2.000 ảnh test**).
Mỗi lượt chỉ sửa **một** yếu tố trong `lab/s1/pipeline.py`, giữ nguyên agreement ≥ 98% so với bản tham chiếu FP32.

---

## Tổng hợp kết quả các tag

| Thứ tự | Tag | Trạng thái | Train (img/s) | Speed-up Train | Infer (img/s) | Speed-up Infer | Infer p95* (ms) | Cold start (s) | Loss tail | Agreement |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | `baseline` | Mốc đầu | 1012 | 1.00× | 3806 | 1.00× | 2.40 | 0.084 | 1.847 | 1.000 |
| 1 | `gpu_preproc` | Giữ | 1022 | 1.01× | 5839 | 1.53× | 2.43 | 0.081 | 1.878 | 0.997 |
| 2 | `no_item_sync` | Giữ | 1053 | 1.04× | 5849 | 1.54× | 2.72 | 0.089 | 1.896 | 0.996 |
| 3 | `batch` | Giữ | 3134 | 3.10× | 11243 | 2.95× | 22.29 | 0.110 | 1.856 | 0.997 |
| 4 | `amp` | **Export (`s1.json`)** | **5386** | **5.32×** | **26166** | **6.88×** | **8.26** | **0.098** | **1.777** | **0.999** |
| 5 | `channels_last` | **Không giúp → Revert** | 5384 | 5.32× | 22839 | 6.00× | 10.34 | 0.101 | 1.777 | 0.999 |
| 6 | `workers4` | **Không giúp → Revert** | 2246 | 2.22× | 541 | 0.14× | 68.14 | 2.843 | 1.777 | 0.999 |

*\*Lưu ý về `Infer p95`: đây là **latency mỗi batch** (không phải mỗi ảnh). Ngoài ra, từ tag `batch` trở đi (`INFER_BATCH = 256` trên 2.000 ảnh test), infer chỉ có **8 batch** (`7 × 256 + 208`); khi số mẫu `< 20`, `bench.py` lấy `max` làm `p95`, nên `8.26 ms` thực chất là batch chậm nhất trong 8 batch chứ không phải phân vị thứ 95 thật.*

---

## Chi tiết từng lượt

### 0. `baseline`
- **Số đo (`profile_baseline_summary.json` & `bench_baseline.json`):** `data_wait_ms = 2.504 ms`, `compute_ms = 13.485 ms` ở `batch=16`; train `1012 img/s` (`9.879 s/epoch`, 625 steps); infer `3806 img/s` (`p50 = 1.48 ms`, `p95 = 2.40 ms`).
- **Tách thời gian infer từ `bench_baseline.json`:** Tổng thời gian infer là `2000 / 3805.6 = 0.526 s`, trong khi tổng `per_batch_ms` (thời gian model thực chạy) chỉ là `0.211 s` — nghĩa là **~60% thời gian infer nằm ngoài model** (chủ yếu là PIL resize/normalize từng ảnh trên CPU trong `DataLoader`).

### 1. `gpu_preproc`
- **Nút thắt thấy (từ số đo baseline):** Ở infer, 60% thời gian (`0.315 s / 0.526 s`) nằm ngoài model do PIL resize (32×32 → 64×64) và `ToTensor` + `Normalize` chạy tuần tự từng ảnh trên CPU trong `Dataset.__getitem__`. (Ảnh `uint8` 32×32 cũng nhỏ hơn `float32` 64×64 tới **16×** — 4× số byte/pixel và 4× số pixel — nhưng PCIe không phải nút thắt chính vì toàn bộ tập test chưa tới 100 MB).
- **Đổi gì:** Trả raw `uint8` NHWC 32×32 từ `ParcelImages`; chuyển `permute`, `/255`, `F.interpolate`, và `(x - mean) / std` lên GPU theo cả batch (`gpu_preprocess`).
- **Số trước → sau:**
  - Train: `1012 → 1022 img/s` (`9.879 → 9.787 s/epoch`, `1.01×`)
  - Infer: `3806 → 5839 img/s` (`1.53×`), `p95: 2.40 → 2.43 ms`, `agreement = 0.997`
  - Thời gian ngoài model ở infer (`bench_gpu_preproc.json`): tổng `2000 / 5839.4 = 0.343 s`, model chạy `0.229 s` → phần ngoài model giảm từ **60% xuống 33%**.
- **Vì sao:** Infer tăng tốc rõ rệt (`1.53×`) vì bỏ được bottleneck PIL trên CPU. Ngược lại, train gần như không đổi vì theo `profile_baseline_summary.json`, train chỉ chờ dữ liệu `2.50 ms` trong ~`16 ms` mỗi step — tức **train vốn không bị chặn ở dữ liệu**, nên tăng tốc phần dữ liệu không giúp train nhanh hơn.

### 2. `no_item_sync`
- **Nút thắt thấy:** Vòng lặp `train_one_epoch` gọi `loss.item()` ở từng step, ép CPU phải dừng chờ GPU tính xong hoàn toàn mỗi batch mới được chạy step tiếp theo.
- **Đổi gì:** Giữ `loss.detach()` trên GPU trong list `losses`, chỉ chuyển về CPU một lần cuối epoch (`torch.stack(losses).float().cpu().tolist()`).
- **Số trước → sau:**
  - Train: `1022 → 1053 img/s` (`9.787 → 9.494 s/epoch`, `1.04×`)
  - Infer: `5839 → 5849 img/s` (không đổi vì infer không gọi `.item()`), `agreement = 0.996`
- **Vì sao:** Bỏ sync giúp CPU chuẩn bị batch tiếp theo song song với GPU, nhưng ở `batch=16` (625 steps) mỗi kernel quá nhỏ và số lần dispatch quá nhiều nên chi phí CPU gửi kernel vẫn chiếm phần lớn thời gian; bỏ `.item()` chỉ cải thiện được ~3%.

### 3. `batch`
- **Nút thắt thấy:** Với `batch=16`, mỗi kernel chạy trên GPU quá nhỏ nên chi phí CPU gửi (dispatch/launch) kernel qua 625 steps chiếm phần lớn thời gian, đồng thời GPU chưa được bão hòa công việc (VRAM `8188 MiB` vẫn còn dư rất nhiều chỗ để tăng batch).
- **Đổi gì:** Tăng `BATCH_SIZE: 16 → 128` (giảm từ 625 xuống 79 steps/epoch) và `INFER_BATCH: 16 → 256` (8 batches).
- **Số trước → sau:**
  - Train: `1053 → 3134 img/s` (`9.494 → 3.191 s/epoch`, `3.10×` so với baseline), `loss_tail_mean: 1.896 → 1.856`
  - Infer: `5849 → 11243 img/s` (`2.95×` so với baseline), `p50: 1.69 → 20.58 ms`, `p95* (max 8 batch): 2.72 → 22.29 ms`, `agreement = 0.997`
- **Vì sao:** Tăng batch size giảm ~8× số lần CPU launch kernel và tăng mức độ song song trên các SM của GPU. Đúng theo đánh đổi throughput–latency: throughput tăng ~2–3× nhưng latency mỗi batch (`p95*`) tăng từ `2.72 ms` lên `22.29 ms` do mỗi batch xử lý nhiều ảnh hơn 16 lần.

### 4. `amp` (được export ra `results/s1.json`)
- **Nút thắt thấy:** Khi đã tăng batch lên 128/256, pipeline chuyển sang compute/memory-bandwidth bound ở FP32, chưa tận dụng được Tensor Core trên RTX 4060 (`sm_89`).
- **Đổi gì:** Bật `torch.autocast(..., dtype=torch.float16)` + `GradScaler` trong `train_one_epoch`, và `torch.autocast(..., dtype=torch.float16)` trong `infer_step`.
- **Số trước → sau:**
  - Train: `3134 → 5386 img/s` (`3.191 → 1.857 s/epoch`, `5.32×` so với baseline), `loss_tail_mean = 1.777` (dao động bình thường giữa các lần chạy, đạt yêu cầu không tệ hơn `1.15×` baseline)
  - Infer: `11243 → 26166 img/s` (`6.88×` so với baseline), `p50: 20.58 → 7.61 ms`, `p95* (max 8 batch): 22.29 → 8.26 ms`, `cold: 0.098 s`, `agreement = 0.999`
- **Vì sao:** FP16 kích hoạt Tensor Cores của kiến trúc Ada Lovelace (`sm_89`) và giảm một nửa lượng dữ liệu activation/feature map đọc ghi trên VRAM, nên vừa tăng mạnh throughput vừa kéo giảm latency mỗi batch từ `22.29 ms` xuống `8.26 ms`.

---

## Các lượt thử KHÔNG giúp ích (đã revert)

### 5. `channels_last` (Không giúp ích → Revert về `amp`)
- **Giả thuyết thử:** Khi đã bật FP16 Tensor Core, thử chuyển model và tensor sang layout `NHWC` (`torch.channels_last`) xem có tối ưu thêm convolution hay không.
- **Đổi gì:** Chuyển `model` và batch ảnh sang `memory_format=torch.channels_last`.
- **Số trước → sau:**
  - Train: `5386 → 5384 img/s` (`1.857 → 1.857 s`, gần như không đổi)
  - Infer: `26166 → 22839 img/s`, `p95*: 8.26 → 10.34 ms` (thời gian từng batch trong `per_batch_ms` dao động từ `6.45` đến `10.34 ms`), `agreement = 0.999`
- **Vì sao không giúp:** `channels_last` không mang lại lợi ích nào ở đây: tốc độ train giữ nguyên (`5384` vs `5386`), chênh lệch ở infer nằm trong cùng cỡ dao động giữa các batch (`6.4–10.3 ms`), và ảnh `64×64` quá nhỏ để layout `NHWC` tạo khác biệt rõ rệt (muốn khẳng định độ lệch chính xác cần đo lặp lại nhiều lần). Vì không cải thiện được gì nên revert về `amp`.

### 6. `workers4` (Không giúp ích → Revert về `amp`)
- **Giả thuyết thử:** Thử tăng số worker của `DataLoader` (`NUM_WORKERS: 0 → 4`) để chuẩn bị batch song song trên nhiều CPU core.
- **Đổi gì:** Đặt `NUM_WORKERS = 4` trên nền code `amp`.
- **Số trước → sau:**
  - Train: **`5386 → 2246 img/s` (chậm đi 2.4×**, `1.857 → 4.452 s/epoch`)
  - Infer: **`26166 → 541 img/s` (chậm đi ~48×!)**, `p95*: 8.26 → 68.14 ms`, `cold_start_s: 0.098 → 2.843 s`
  - Tách thời gian infer (`bench_workers4.json`): tổng thời gian infer là `2000 / 540.6 = 3.700 s`, trong khi model chỉ chạy `0.124 s` — **96.7% (~97%) thời gian nằm ngoài model**.
- **Vì sao không giúp:**
  1. Sau lượt `gpu_preproc`, `ParcelImages` chỉ giữ tensor sẵn trong RAM và `__getitem__` chỉ là thao tác index cực nhẹ (không còn PIL hay I/O đĩa).
  2. Python `3.15` trên Linux mặc định khởi động process bằng **`forkserver`**. Mỗi worker là một process mới, phải `import` lại `torch` và nhận dataset (~30 MB) qua `pickle`.
  3. `DataLoader` không dùng `persistent_workers=True`, nên mỗi lần duyệt loader lại tạo 4 worker mới và phải trả toàn bộ chi phí khởi động + IPC đó (`cold_start` nhảy lên `2.843 s`, infer mất `3.700 s` cho `0.124 s` chạy model), chậm hơn rất nhiều so với `num_workers=0` đọc trực tiếp trong main process.
