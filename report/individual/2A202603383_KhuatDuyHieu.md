# Báo cáo cá nhân · Lab 17

## 1. Thông tin học viên

- **Họ và tên:** Khuất Duy Hiếu
- **MSSV:** `2A202603383` (khai báo tại [submission/student.txt](../../submission/student.txt))
- **Lớp:** K5 · L3/L4 · Track 2
- **Email:** `hieukhuatduy@gmail.com`
- **Link repo bài nộp:** `https://github.com/KhuatHieu/K5-L3L4-Track2-DAY17-KhuatDuyHieu-2A202603383-GPU-Platform`
- **Ngày học Day17 theo lịch lớp:** `2026-12-01`
- **Môi trường S1 và laptop S2:** Cùng chạy trực tiếp trên máy cá nhân Linux (`7.3.6-300.fc45.x86_64`), CPU `Intel Core Ultra 7 155H` (16 core vật lý: 6 P-core + 8 E-core + 2 LP E-core; 22 logical CPUs), GPU `NVIDIA GeForce RTX 4060 Laptop GPU` (`8188 MiB` VRAM, Compute Capability `8.9 / sm_89`, Driver `620.73.04`), Python `3.15.2`, PyTorch `2.15.0+cu132`, cuDNN `9.2.6` — ghi nhận trong [results/env.json](../../results/env.json) và [results/local.json](../../results/local.json).
- **Nguồn S1:** Sử dụng **100% số đo trên GPU thật** (`NVIDIA GeForce RTX 4060 Laptop GPU`), không dùng fixture dự phòng.

---

## 2. Tóm tắt cách làm

1. **S1 (Một GPU):** Chạy `check env`, tạo dữ liệu `cifar10k.npz`, đo `baseline` + `profile` trước khi sửa [lab/s1/pipeline.py](../../lab/s1/pipeline.py). Thực hiện tuần tự từng thay đổi một (`gpu_preproc` → `no_item_sync` → `batch` → `amp`), kiểm chứng thêm 2 thay đổi không mang lại lợi ích (`channels_last` và `workers4`) rồi revert về `amp` và export ra [results/s1.json](../../results/s1.json).
2. **S2 (Cụm worker):** Sửa lỗi `spawn`/pickle và triển khai `run_async` trong [lab/s2/demo_spawn.py](../../lab/s2/demo_spawn.py) và [lab/s2/executors.py](../../lab/s2/executors.py); sửa khóa chia shard và hàm băm ổn định trong [lab/s2/shard.py](../../lab/s2/shard.py); cài đặt `policy_queue` trong [lab/s2/policy.py](../../lab/s2/policy.py). Lưu và commit [submission/s2/predictions.yaml](../../submission/s2/predictions.yaml) (`n_workers: 8`) **trước** khi chạy `matrix`, `scale`, `shard`, `autoscale` và export [results/s2.json](../../results/s2.json). Bổ sung [submission/s2/replay_cold.py](../../submission/s2/replay_cold.py) để kiểm chứng ảnh hưởng của `T_cold` lên hai policy.
3. **S3 (Thiết kế scale 100×):** Thiết kế mở rộng ứng dụng **LogiX-VN Parcel Classifier** từ 1 trạm (`20 req/s`) lên 100 trạm (`2,000 req/s` peak, `SLO p95 <= 150 ms`) dựa trực tiếp trên số liệu đo ở S1 và S2, kèm 3 Kubernetes manifests và kiểm tra nhất quán qua `python run.py s3 check`.
4. **Trạng thái hoàn thành & giới hạn:** Hoàn thành toàn bộ **CP1–CP5** (`run.py status` đạt **14/14**, `run.py grade` đạt **67/67** điểm script ước tính, `11/11` unit test qua bằng `unittest`). Chưa thực hiện các phần stretch/bonus (`YOLOX`, `torch.distributed`, `Ray`, `3.14t`) và chưa có điểm đánh giá định tính + vấn đáp của TA (33 điểm).

---

## 3. Kết quả và bằng chứng

### S1 — GPU

- **Tài liệu giải thích:** [STACK.md](../../submission/s1/STACK.md), [OPTIMISE.md](../../submission/s1/OPTIMISE.md) (commit `3274fd5`).
- **Kết quả export:** [s1.json](../../results/s1.json) (tag `amp`, commit `3759631`) — `X_gpu_img_s = 26,165.64 img/s` (`6.88×` infer), train `5,386 img/s` (`5.32×`), `p50 = 7.61 ms`, `p95* (max 8 batch) = 8.26 ms`, `T_cold_s = 0.098 s`, `agreement = 0.999`.
- **Các tag đã chạy và raw benchmark/profile:**
  - `baseline` (`9f739b4`): [bench_baseline.json](../../results/s1/bench_baseline.json), [profile_baseline_summary.json](../../results/s1/profile_baseline_summary.json), [trace_baseline.json](../../results/s1/trace_baseline.json) — train `1,012 img/s` (`data_wait = 2.50 ms`, `compute = 13.48 ms`), infer `3,806 img/s` (`59.9%` thời gian nằm ngoài model do PIL trên CPU).
  - `gpu_preproc` (`2f62cee`): [bench_gpu_preproc.json](../../results/s1/bench_gpu_preproc.json) — train `1,022 img/s` (`1.01×`, không tăng nhiều vì train không bị nghẽn ở dữ liệu), infer `5,839 img/s` (`1.53×`, phần ngoài model giảm còn `33.1%`).
  - `no_item_sync` (`a6cbfdd`): [bench_no_item_sync.json](../../results/s1/bench_no_item_sync.json) — train `1,053 img/s` (`1.04×`), infer `5,849 img/s`.
  - `batch` (`c552aea`): [bench_batch.json](../../results/s1/bench_batch.json) — train `3,134 img/s` (`3.10×`, giảm từ 625 xuống 79 steps/epoch), infer `11,243 img/s` (`2.95×`, `max 8 batch = 22.29 ms`).
  - `amp` (`4bd1e92`): [bench_amp.json](../../results/s1/bench_amp.json) — train `5,386 img/s` (`5.32×`, `loss_tail_mean = 1.777`), infer `26,166 img/s` (`6.88×`, `max 8 batch = 8.26 ms`).
- **Hai thay đổi không giúp ích (đã revert về `amp`):**
  - `channels_last` (`a398605`, revert `2bd2fba`, [bench_channels_last.json](../../results/s1/bench_channels_last.json)): train gần như giữ nguyên (`5,384` vs `5,386 img/s`), infer `22,839 img/s` (`per_batch_ms` dao động `6.45–10.34 ms`); ảnh `64×64` quá nhỏ để layout NHWC tạo khác biệt rõ rệt và chênh lệch nằm trong cỡ dao động giữa các batch.
  - `workers4` (`8e23d07`, revert `4f27f28`, [bench_workers4.json](../../results/s1/bench_workers4.json)): train giảm còn `2,246 img/s`, infer tụt xuống `541 img/s` (`cold_start = 2.843 s`, tổng infer `3.700 s` trong khi model chỉ chạy `0.124 s`, tức `96.7%` thời gian nằm ngoài model). Nguyên nhân: sau `gpu_preproc` dataset nằm sẵn trong RAM, đặt `NUM_WORKERS = 4` trên Python `3.15` Linux (dùng `forkserver` mặc định, không bật `persistent_workers`) buộc mỗi lượt duyệt phải khởi tạo lại 4 process con, import `torch` và truyền dataset `~30 MB` qua `pickle`.

### S2 — Cụm worker

- **Dự đoán trước khi đo:** [predictions.yaml](../../submission/s2/predictions.yaml) (`n_workers: 8`, commit `8abb771`, lưu trước commit đo `matrix` `3409ac7`).
- **Phân tích và dữ liệu xuất:** [FINDINGS.md](../../submission/s2/FINDINGS.md), [s2.json](../../results/s2.json), [replay_cold.py](../../submission/s2/replay_cold.py) (commit `80d201e`).
- **Bằng chứng từng bậc:**
  - *Spawn & executors (`bac9fae`):* [demo_spawn.py](../../lab/s2/demo_spawn.py) chạy ổn định với `if __name__ == "__main__":`; [executors.py](../../lab/s2/executors.py) truyền hàm module-level và giải nén tuple đối số (`*zip(*tasks)`) thay cho `lambda`, đồng thời dùng `asyncio.Semaphore(n)` + `asyncio.gather` trong `run_async`.
  - *Matrix 12/12 ô:* [matrix.json](../../results/s2/matrix.json) — `W1` (`0.88 / 3.49 / 0.99×`), `W2` (`6.27 / 5.01 / 0.97×`), `W3` (`7.81 / 7.43 / 7.83×`). Hai ô lệch nhiều nhất (`W1 processes` đoán `6.0` đo `3.49×`; `W3 processes` đoán `5.0` đo `7.43×`) được giải thích chi tiết trong [FINDINGS.md](../../submission/s2/FINDINGS.md).
  - *Scaling W1 (`1, 2, 4, 8`):* [scale_w1_processes.json](../../results/s2/scale_w1_processes.json) — `S(1,2,4,8) = 1.00 / 1.94 / 3.19 / 4.21` (`1.44 / 0.74 / 0.45 / 0.34 s`), fit `s ≈ 0.121` nhưng `s` suy ra tăng theo `n` (`0.031 → 0.085 → 0.129`) phản ánh kiến trúc CPU lai (`6 P-core + 8 E-core + 2 LP E-core`) và giảm xung turbo đa nhân.
  - *Shard:* [shard.py](../../lab/s2/shard.py) và [shard.json](../../results/s2/shard.json) — xử lý đúng `6000/6000` kiện (`0` trùng, `0` mất), `imbalance = 1.02×` (`<= 1.25`).
  - *So sánh 2 policy:* [autoscale_cpu_sim.json](../../results/s2/autoscale_cpu_sim.json) (`scale_changes = 0`, `p95_wait_s = 185 s`, `slo_violation_rate = 94.4%`, `cost = 38801.8`) so với [autoscale_queue_sim.json](../../results/s2/autoscale_queue_sim.json) (`scale_changes = 12`, `worker_seconds = 370.0`, `p95_wait_s = 1 s`, `slo_violation_rate = 0.0%`, `cost = 370.0`), kèm replay với `T_cold` `15 s` (`cost = 792.2`) và `40 s` (`cost = 6238.6`).

### S3 — Thiết kế scale

- **Ứng dụng được chọn:** **LogiX-VN Parcel Classifier** (`peak_rps = 2,000`, `peak_to_avg = 4`, `slo_p95_ms = 150`, commit `ddca76e`).
- **Tài liệu thiết kế (trả lời đủ 8 câu hỏi theo các mục 1–8):** [DESIGN.md](../../submission/s3/DESIGN.md) và [design.yaml](../../submission/s3/design.yaml).
- **Manifests (`submission/s3/manifests/`):**
  - [deployment.yaml](../../submission/s3/manifests/deployment.yaml): `Deployment` cho `resnet18-infer` (`nvidia.com/gpu: 1`, `nodeSelector`, `tolerations`, `topologySpreadConstraints`, `startupProbe`, `readinessProbe`, `livenessProbe`).
  - [service.yaml](../../submission/s3/manifests/service.yaml): `Service` ClusterIP cổng `8000`.
  - [keda-scaledobject.yaml](../../submission/s3/manifests/keda-scaledobject.yaml): `ScaledObject` kết hợp `cron` pre-scale (`18:30–22:30`), `prometheus` (`queue_depth` fallback) và HPA `scaleDown.stabilizationWindowSeconds: 300`.
- **Bonus/Stretch:** Không thực hiện.

---

## 4. Quyết định kỹ thuật

- **Quyết định 1 — Chọn `amp` và revert `channels_last`, `workers4` (S1, commits `4bd1e92`..`3759631`):** Dùng `torch.autocast(float16)` + `GradScaler` cùng `batch=128/256` và `gpu_preprocess` giúp tăng tốc infer `6.88×` và train `5.32×` mà vẫn giữ `agreement = 0.999`. Hai thử nghiệm `channels_last` và `workers4` đều làm giảm hiệu năng thực tế nên được revert thay vì giữ theo cảm tính.
- **Quyết định 2 — Shard ổn định bằng `parcel_id` + `zlib.crc32` và `policy_queue` tính cả `starting` (S2, commit `bac9fae`):** Dùng toàn bộ `parcel_id` thay cho tiền tố depot (vốn lệch ~45% vào `HCM`) và `zlib.crc32` thay cho `hash()` (bị salt ngẫu nhiên theo `PYTHONHASHSEED` giữa các process), giúp giảm `imbalance` xuống `1.02×`. Với autoscaler, đếm tổng `ready + starting` và giữ đỉnh khuyến nghị trong cửa sổ `HOLD_COLD * cold_s` giúp giảm chi phí từ `38801.8` xuống `370.0` (và đạt `0.50–0.71×` policy tham chiếu trên các seed công khai).
- **Quyết định 3 — Dùng replica GPU thứ 2 cho HA và pre-scale theo lịch thay vì reactive queue thuần túy (S3, commit `ddca76e`):** Vì 1 GPU L4 dư sức xử lý `2,000 req/s` với batch `32–64`, replica thứ 2 chủ yếu để đảm bảo HA trên 2 node tách biệt (`topologySpreadConstraints`). Đồng thời, kết quả replay `T_cold = 15 s` cho thấy đợi scale phản ứng lúc peak sẽ dồn hàng nghìn request làm vỡ SLO `150 ms`, nên phải pre-scale trước `18:30` bằng KEDA `cron`.

### Con số bảo vệ khi vấn đáp

- **Con số chọn bảo vệ:** `X_gpu_img_s = 26,165.64 img/s` (trong [results/s1.json](../../results/s1.json) và [submission/s3/design.yaml](../../submission/s3/design.yaml)).
- **Nguồn đo & đơn vị:** Đo trực tiếp từ [lab/s1/bench.py](../../lab/s1/bench.py) trên 2.000 ảnh test của `cifar10k.npz` ở tag `amp` (`batch=256`, FP16, RTX 4060 Laptop GPU, 8 batch `7 × 256 + 208`), đơn vị **ảnh/giây (`img/s`)**.
- **Tác động khi điều kiện đầu vào thay đổi:**
  - Nếu giảm `INFER_BATCH` xuống `64` hoặc `16` để đảm bảo SLO latency trong hệ thống online, overhead launch kernel tăng và độ bão hòa SM giảm nên `X_gpu` thực tế giảm xuống (nhưng vẫn cao hơn mức `2,000 req/s` của 100 trạm).
  - Nếu ảnh đầu vào có độ phân giải lớn hơn (ví dụ `224×224` thay vì `64×64`) hoặc ở dạng JPEG chưa giải mã sẵn như trong S3, khối lượng tính toán mỗi ảnh tăng mạnh (~12× số pixel) và phát sinh thêm bước decode JPEG trên CPU (`api-gateway`), làm throughput hệ thống giảm tương ứng và đẩy nút thắt sang tầng giải mã/băng thông bộ nhớ.

---

## 5. Khó khăn và cách xử lý

- **S1 (`workers4` trên Python 3.15):** Khi bật `NUM_WORKERS = 4`, tốc độ infer tụt từ `26,166` xuống `541 img/s` và `cold_start` tăng lên `2.843 s`. Kiểm tra cho thấy Python 3.15 trên Linux dùng `forkserver` mặc định và `DataLoader` không có `persistent_workers`, khiến chi phí tạo process + pickle dataset `~30 MB` lấn át thời gian chạy model (`0.124 s`). Đã ghi nhận số đo và revert về `NUM_WORKERS = 0`.
- **S2 (`spawn` và `shard`):** Starter code lỗi khi bật `spawn` do thiếu guard `if __name__ == "__main__":` trong `demo_spawn.py` và dùng `lambda` không pickle được trong `run_processes`; `shard.py` mất/trùng kiện khi mỗi process sinh `hash()` khác nhau và lệch tải theo tiền tố depot. Đã sửa đúng contract, xác minh lại qua `python run.py s2 spawn` và `python run.py s2 shard`.
- **Môi trường kiểm thử:** Máy không cài `pytest`, đã chạy thay thế bằng `.venv/bin/python -m unittest discover -s tests`, toàn bộ `11/11` test đều pass.
- **S3 (cấu hình KEDA & giả định):** Ban đầu nhầm vai trò `cooldownPeriod` của KEDA cho scale-down `2 → 1` và thiếu `startupProbe`/`nodeSelector`/`topologySpreadConstraints` trong manifest. Sau khi rà soát lại đặc tả KEDA và HPA, đã sửa sang `advanced.horizontalPodAutoscalerConfig.behavior.scaleDown.stabilizationWindowSeconds: 300`, bổ sung KEDA `cron` trigger và hoàn thiện `Deployment` manifest, sau đó kiểm tra lại `python run.py s3 check` đạt `19/19`.

---

## 6. Tự đánh giá

- **Đối chiếu CP1–CP5 và Rubric:**
  - **CP1:** Đạt (`env.json`, `local.json`, `student.txt`, `cifar10k.npz`).
  - **CP2 (S1):** Đạt **25/25** điểm script (`baseline` hợp lệ GPU thật, 6 lượt đo + 1 baseline, `infer` `6.88×`, `train` `5.32×`, `agreement = 0.999`, `s1.json` hợp lệ, đủ `STACK.md` và `OPTIMISE.md`).
  - **CP3–CP4 (S2):** Đạt **30/30** điểm script (`predictions.yaml` commit trước `matrix`, 12/12 ô matrix, `demo_spawn` pass, `shard` `imbalance = 1.02×`, `policy_queue` đạt `0.50–0.71×` reference trên public seeds, đủ `scale_w1_processes.json` và `FINDINGS.md`).
  - **CP5 (S3):** Đạt **12/12** điểm script (`run.py s3 check` **19/19** checks pass).
  - **Tổng tự kiểm script (`python run.py grade`):** **67/67 điểm script ước tính** (chỉ phản ánh các seed công khai và kiểm tra tự động; **33 điểm đánh giá của TA** theo `RUBRIC.md` và vấn đáp 2 phút chưa chấm). Không có cảnh báo sửa file `FROZEN`.
- **Khai báo sử dụng công cụ AI (theo [RULES.md](../../RULES.md)):**
  - **Công cụ đã dùng:** Antigravity (trợ lý AI dùng mô hình Gemini).
  - **Mục đích sử dụng:** Giải thích ý nghĩa các sản phẩm cần nộp (`STACK.md`, `OPTIMISE.md`, `predictions.yaml`, `FINDINGS.md`, `S3`), hỗ trợ soạn thảo khung văn bản và manifest từ các con số/kết quả đo của học viên.
  - **Phần học viên tự thực hiện và tự kiểm chứng:** Toàn bộ code thực hành và benchmark trên GPU/CPU thật (`lab/s1/pipeline.py`, `lab/s2/*`), các lượt chạy `profile`, `bench`, `matrix`, `scale`, `shard`, `autoscale`, rà soát phản biện toàn bộ các lập luận kỹ thuật (tách thời gian model vs ngoài model ở S1, giải thích phần cứng lai Core Ultra 7 155H và giới hạn Amdahl ở S2, sửa lỗi KEDA `cooldownPeriod` vs HPA `stabilizationWindowSeconds`, phân tích `λ·T_cold` và HA ở S3), chạy lại script kiểm chứng `replay_cold.py`, `run.py s3 check`, `run.py grade`, `run.py status` và `unittest`.

---

## 7. Tài liệu tham khảo

- Tài liệu hướng dẫn trong repo: [docs/s1-gpu.md](../../docs/s1-gpu.md), [docs/s2-cluster.md](../../docs/s2-cluster.md), [docs/s3-design.md](../../docs/s3-design.md), [CHECKPOINTS.md](../../CHECKPOINTS.md), [RUBRIC.md](../../RUBRIC.md), [RULES.md](../../RULES.md).
- Tài liệu kỹ thuật chính thức ngoài repo:
  - PyTorch Automatic Mixed Precision (`torch.autocast`, `GradScaler`): `https://pytorch.org/docs/stable/amp.html`
  - PyTorch `DataLoader` & Python `multiprocessing` (`spawn` / `forkserver`): `https://docs.python.org/3/library/multiprocessing.html`
  - Python `zlib.crc32`: `https://docs.python.org/3/library/zlib.html#zlib.crc32`
  - KEDA `ScaledObject` specification (`cooldownPeriod` & HPA `scaleDown` behavior): `https://keda.sh/docs/latest/concepts/scaling-deployments/`
