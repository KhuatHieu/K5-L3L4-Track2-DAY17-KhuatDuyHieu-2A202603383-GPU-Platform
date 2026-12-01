# S2 · Phân tích kết quả (`submission/s2/FINDINGS.md`)

Môi trường đo: CPU **Intel Core Ultra 7 155H** (16 core vật lý: 6 P-core + 8 E-core + 2 LP E-core; 22 logical CPUs), Python `3.15.2` (start method `spawn`), `n_workers = 8`.

---

## 1. Bảng dự đoán so với số đo (`matrix.json`)

| Workload | `threads` (Dự đoán → Đo) | `processes` (Dự đoán → Đo) | `async` (Dự đoán → Đo) |
|---|---:|---:|---:|
| **W1** (`w1_route_cost`, seq `1.330 s`, 16 tasks) | `0.90 → 0.88` | **`6.00 → 3.49`** | `1.00 → 0.99` |
| **W2** (`w2_checksum`, seq `1.167 s`, 16 tasks) | `6.50 → 6.27` | `5.00 → 5.01` | `1.00 → 0.97` |
| **W3** (`w3_remote_call`, seq `5.844 s`, 96 tasks) | `7.50 → 7.81` | **`5.00 → 7.43`** | `7.80 → 7.83` |

### Giải thích các ô đoán sát và hai ô lệch nhiều nhất

- **Các ô đoán sát (`W1 threads/async`, `W2`, `W3 threads/async`):**
  - `W1 threads = 0.88×` (`1.510 s` vs `1.330 s`): Python thuần giữ GIL nên 8 thread chạy tuần tự và chậm hơn ~12% do tranh chấp GIL/context-switch.
  - `W2 threads = 6.27×` (`0.186 s` vs `1.167 s`): `hashlib.sha256` trên block 1 MB nhả GIL trong OpenSSL nên chạy song song tốt mà không tốn phí `spawn`.
  - `W3 async = 7.83×` (`0.747 s`) và `W3 threads = 7.81×` (`0.748 s`): IO-bound chờ socket 60 ms nên cả hai đạt gần sát trần `8×`.

- **Ô lệch 1 — `W1 processes`: đoán `6.00×`, đo được `3.49×` (`0.381 s` vs `1.330 s`)**
  - *Không thể quy cho chi phí `spawn`:* Ở `W3 processes`, toàn bộ overhead khởi tạo 8 process Python thuần thư viện chuẩn chỉ khoảng `0.787 - 0.747 ≈ 0.04 s` (và ở đường scale W1 tại `n=1`, chênh lệch so với tuần tự là `1.44 - 1.33 ≈ 0.1 s`). Trong khi đó phần dư so với mức chia đều lý tưởng `1.330 / 8 = 0.166 s` lên tới `0.381 - 0.166 ≈ 0.215 s`.
  - *Giả thuyết hợp lý hơn (cần kiểm chứng thêm, ví dụ so sánh `n=6` với `n=8`):* CPU **Core Ultra 7 155H** là kiến trúc lai (**6 P-core + 8 E-core + 2 LP E-core**). Khi chạy 8 process đồng thời:
    1. Một số worker bị lập lịch sang **E-core**, vốn chậm hơn đáng kể ở vòng lặp tính toán Python thuần;
    2. Xung nhịp Turbo Boost bị hạ khi nhiều core cùng bận;
    3. W1 có **16 task** chia cho 8 worker (mỗi worker ~2 task), nên thời gian kết thúc chung bị quyết định bởi **worker chậm nhất** (straggler chạy trên E-core).

- **Ô lệch 2 — `W3 processes`: đoán `5.00×`, đo được `7.43×` (`0.787 s` vs `5.844 s`)**
  - Tổng thời gian tuần tự của W3 dài (`5.844 s`), thời gian chờ I/O song song với 8 worker là ~`0.747 s` (xấp xỉ `W3 async`).
  - Chi phí `spawn` 8 process Python chỉ dùng thư viện chuẩn (không import `torch`) chỉ tốn khoảng `~0.04 s` (~5% tổng thời gian `0.787 s`), nhỏ hơn nhiều so với mức trừ hao để ra `5.0×`, nên speed-up thực tế đạt `7.43×`.

---

## 2. Fit định luật Amdahl cho `W1 processes` (`scale_w1_processes.json`)

Số đo từ `python run.py s2 scale --w w1 --mode processes --ns 1,2,4,8`:

| `n` | Thời gian (s) | `S(n)` đo được | `S(n)` fit (`s = 0.121`) | `s` suy ra tại từng điểm |
|---:|---:|---:|---:|---:|
| 1 | 1.436 (1.44) | 1.00 | 1.00 | — |
| 2 | 0.740 (0.74) | 1.94 | 1.78 | 0.031 |
| 4 | 0.450 (0.45) | 3.19 | 2.93 | 0.085 |
| 8 | 0.341 (0.34) | 4.21 | 4.33 | 0.129 |

Fit theo công thức $S(n) = \dfrac{1}{s + \frac{1 - s}{n}}$ bằng bình phương tối thiểu cho giá trị trung bình **$s \approx 0.121$**. Tuy nhiên, bảng trên cho thấy **`s` suy ra tăng dần theo `n` (`0.031 → 0.085 → 0.129`)**:

- **Dữ liệu không tuân theo đúng định luật Amdahl:** Amdahl giả định phần tuần tự $s$ là hằng số không đổi theo $n$. Việc $s$ tăng theo $n$ dẫn tới hai hệ quả:
  1. Con số trần lý thuyết hình thức $1/s \approx 8.24\times$ **không có ý nghĩa thực tế** — trần thật thấp hơn nhiều vì $s$ còn tiếp tục tăng khi thêm worker và máy chỉ có `16` core vật lý (trong đó chỉ có `6` P-core).
  2. Hệ số $s \approx 0.121$ ở đây không chỉ là chi phí `spawn`/IPC, mà gộp cả **yếu tố phần cứng lai** (giảm xung turbo đa nhân và worker bị đẩy sang E-core khi `n > 6`), nhất quán với giải thích ở mục 1.

---

## 3. So sánh Policy CPU và Policy Hàng đợi (`autoscale_*_sim.json`)

Kết quả chính thức từ `results/s2/autoscale_cpu_sim.json` và `results/s2/autoscale_queue_sim.json` (`seed = 1848`, `cold_s = 0.098 s` từ S1, `served = 2154` tác vụ IO-bound trong 90 s trace, mô phỏng chạy tiếp cho đến khi hàng đợi rỗng; `cost = worker_seconds + 0.2 × late_task_seconds`, SLO = 2 s):

| Chỉ số | `autoscale_cpu_sim.json` (CPU) | `autoscale_queue_sim.json` (Queue) | Chênh lệch |
|---|---:|---:|---|
| `scale_changes` | `0` | `12` | Queue tự điều chỉnh 12 lần; CPU đứng yên |
| `worker_seconds` | `271.0` | `370.0` | Queue dùng thêm `99` worker-giây |
| `p95_wait_s` | `185 s` | `1 s` | Giảm **185×** |
| `slo_violation_rate` | `94.4%` (`0.9443`) | `0.0%` (`0.0`) | Triệt tiêu vi phạm SLO |
| `late_task_seconds` | `192654.0` | `0.0` | Giảm từ ~192.7k giây xuống `0` |
| **`cost`** | **`38801.8`** | **`370.0`** | Giảm **~105×** |

- **Lý do chặt chẽ khiến `policy_cpu` có `scale_changes = 0`:** Trong `lab/s2/sim.py`, `CPU_PER_BUSY = 0.15`, nên `cpu = busy * 0.15 <= 0.15`, trong khi `policy_cpu` đặt `target = 0.60`. Vì vậy tỉ lệ `ratio = cpu / target` luôn **`<= 0.25`**, khiến `desired = ceil(current * ratio)` không bao giờ lớn hơn `current` (`current = 1 → desired = 1`) bất kể hàng đợi dài bao nhiêu. Do hệ thống không bao giờ scale-up, backlog dồn ứ và `sim.py` tiếp tục chạy xả hàng đợi sau 90 s trace nên `p95_wait_s` đạt tới `185 s`.
- **Ảnh hưởng của `T_cold` thật (reproducible via `python -m submission.s2.replay_cold`):** Vì lần đo S1 chỉ có `T_cold = 0.098 s` (warmup Python, chưa có thời gian khởi động container/node), phép đo mặc định chưa thử thách cơ chế tính `starting` worker. Khi replay lại cùng `seed = 1848` với `T_cold` lớn hơn:

| `T_cold` | CPU: `p95` / `cost` | Queue: `p95` / `worker-giây` / `cost` |
|---:|---:|---:|
| `0.098 s` (từ `s1.json`) | `185 s` / `38801.8` | `1 s` / `370` / `370.0` |
| `15.000 s` | `185 s` / `38801.8` | `4 s` / `660` / `792.2` |
| `40.000 s` | `185 s` / `38801.8` | `21 s` / `1130` / `6238.6` |

**Kết nối sang S3:** Cold start càng dài (`15–40 s`), chi phí và độ trễ của autoscale phản ứng theo hàng đợi càng tăng mạnh (`cost` tăng từ `370 → 792.2 → 6238.6`, `p95` tăng `1 s → 4 s → 21 s`). Vì vậy ở hệ thống production (S3), không thể chỉ dựa vào autoscale phản ứng cho giờ cao điểm dự báo trước mà cần kết hợp **pre-scale theo lịch**.
