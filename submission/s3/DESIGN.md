# LogiX-VN Parcel Classifier — Thiết kế mở rộng 100×

> Tài liệu thiết kế cho phần S3, các con số khớp với [design.yaml](design.yaml) và dẫn chứng từ [results/s1.json](../../results/s1.json), [results/s2.json](../../results/s2.json) và [FINDINGS.md](../s2/FINDINGS.md).

---

## 1. Ứng dụng và tải

- **Ứng dụng:** Phân loại ảnh kiện hàng (ResNet-18, input 64×64) từ camera trên băng chuyền để điều khiển cần gạt chia tuyến giao hàng cho **LogiX-VN**.
- **Luồng đi của 1 request:** Camera chụp ảnh kiện hàng → gửi HTTP POST (JPEG) tới `api-gateway` → validate & **giải mã JPEG trên CPU** thành tensor `uint8` → đẩy qua gRPC tới dynamic batcher → `resnet18-infer` (GPU) chuẩn hóa + resize + chạy ResNet-18 FP16 → trả nhãn tuyến về trạm.
- **Giả định tải (1× → 100×) & độ trễ mạng:**
  - Hiện tại (1×): 1 trạm xử lý tối đa **20 kiện/giây**.
  - Mục tiêu (100×): 100 trạm hoạt động đồng thời → **`peak_rps = 2,000 req/s`** trong khung giờ cao điểm tối **18:30–22:30 (4 giờ/ngày)**; trung bình cả ngày **`500 req/s`** (`peak_to_avg = 4`).
  - **`slo_p95_ms = 150 ms`**: băng chuyền chạy ~1 m/s, toàn bộ round-trip phải xong trong 150 ms. Vì 100 trạm trải khắp cả nước nhưng đặt **1 cluster tập trung**, riêng RTT mạng giữa Hà Nội và TP.HCM đã mất khoảng **~30 ms** — tức phần xử lý phía server (`api-gateway` + hàng đợi + `resnet18-infer`) chỉ còn ngân sách tối đa ~`120 ms` (nếu mở rộng thêm về sau cần tách cluster theo 2–3 miền).

---

## 2. Nút thắt nằm ở đâu, và bạn biết bằng cách nào

- **Tầng `api-gateway` (IO + CPU-bound vì giải mã JPEG):**
  - S1 đo trên **mảng ảnh `uint8` đã giải mã sẵn trong RAM**, còn hệ thống thực nhận **JPEG** qua HTTP. Do đó bước **decode JPEG + validate** trên CPU của `api-gateway` có thể trở thành nút thắt CPU-bound.
  - Theo **S2 (`scale_w1_processes.json` & `FINDINGS.md`)**, tác vụ CPU thuần trên Python/hybrid CPU bị giới hạn bởi phần không song song tăng dần theo số worker (`s` từ `0.031 → 0.129`, fit chung `s ≈ 0.121`), và hiệu quả tăng thêm giảm mạnh sau 4–6 process. Vì vậy cần giới hạn số worker/pod vừa phải (ví dụ 4–6 worker) và scale ngang theo số pod.
  - *(Lưu ý trung thực: con số `800 rps/replica` cho `api-gateway` hiện là **giả định chưa đo trực tiếp** với thư viện decode JPEG thực tế như `libjpeg-turbo`/OpenCV, cần load-test trước khi deploy production).*
- **Tầng `resnet18-infer` (GPU-bound):**
  - Theo **S1 (`results/s1.json`)**, sau khi chuyển tiền xử lý lên GPU, bỏ sync `.item()`, tăng batch và bật FP16 AMP, 1 GPU đạt **`X_gpu_img_s = 26,165.64 img/s`** (batch 256, `p95 = 8.26 ms`, `T_cold_s = 0.098 s`). Ngay cả khi chạy batch nhỏ (`batch=16` ở `gpu_preproc` FP32), 1 GPU đã đạt `5,839 img/s`, và với batch `32–64` FP16 thì **1 GPU dư sức gánh > 2,000 req/s** trong ngưỡng SLO.
  - Theo **S2 (`results/s2.json` & `replay_cold.py`)**, autoscale theo CPU không phản ứng khi nghẽn I/O/hàng đợi (`cpu_policy_p95_wait_s = 185 s`, `scale_changes = 0`). Đồng thời, khi `T_cold` tăng lên `15 s` hoặc `40 s`, ngay cả queue policy cũng đội chi phí (`370 → 792 → 6239`) và `p95` tăng (`1 s → 4 s → 21 s`).

---

## 3. Sizing

1. **`api-gateway` (`cpu`/`io`-bound, `load_share = 1.0`):**
   - Giả định `per_replica_rps = 800 req/s` (cần đo kiểm chứng với decode JPEG thật), `target_util = 0.7`.
   - `replicas_peak = ceil(2000 / (800 × 0.7)) = ceil(3.57) = 4` pods (`replicas_min = 1`).
   - `W = 0.015 s` → `in_flight = 2000 × 0.015 = 30` requests.

2. **`resnet18-infer` (`gpu`-bound, `load_share = 1.0`):**
   - **Lý do chọn `per_replica_rps = 2,000` và `replicas_peak = 2`:** Như đã phân tích ở mục 2, 1 GPU L4 dư năng lực tính toán cho `2,000 req/s` ở dynamic batch `32–64`. Đặt trần vận hành an toàn mỗi replica ở `2,000 req/s` với `target_util = 0.7` cho ra `replicas_peak = ceil(2000 / (2000 × 0.7)) = 2` GPU replicas. **Replica thứ 2 thực chất nhằm đảm bảo High Availability (HA)** (chịu được 1 node/pod lỗi hoặc rolling update không gián đoạn), chứ không phải vì thiếu GPU FLOPS.
   - `W = 0.025 s` (dynamic batch wait + forward + RPC) → `in_flight = 2000 × 0.025 = 50` requests.
   - **Phân tích cold start (`λ · T_cold`) và kết luận thiết kế:**
     - Nếu GPU node đã sẵn trong cluster (image đã cache), thời gian khởi động pod Python + load weights `44.8 MB` + warmup khoảng `T_cold = 15 s` (còn nếu phải dựng GPU node mới và kéo image PyTorch lớn, cold start thực tế sẽ mất **vài phút**).
     - Với `T_cold = 15 s`, lượng request đến trong thời gian chờ pod mới ở mức peak là `λ · T_cold = 2000 × 15 = 30,000` requests. Nếu 1 pod bị quá tải (ví dụ kịch bản lưu lượng vượt ngưỡng 1 pod) và đợi scale-up phản ứng mất 15 s, hàng nghìn request sẽ dồn ứ và **chắc chắn làm vỡ SLO 150 ms** (khớp với mô phỏng S2 khi `T_cold = 15 s` kéo `p95_wait_s` lên `4 s`).
     - **Kết luận thiết kế:** Không dùng reactive queue scaling đơn thuần cho giờ cao điểm; phải **bật sẵn replica thứ 2 trước 18:30 bằng `schedule` (KEDA cron)** trong 4 giờ cao điểm (`18:30–22:30`), còn `queue_depth` chỉ dùng dự phòng cho tải bất thường ngoài lịch.

---

## 4. Kiến trúc

```mermaid
flowchart LR
  C["100 Trạm Camera toàn quốc<br/>(RTT ~30ms · peak 2,000 req/s)"] -->|"HTTP POST JPEG"| GW["api-gateway<br/>Deployment (1–4 pods)<br/>Decode JPEG + validate<br/>scale: concurrency"]
  GW -->|"uint8 tensor · gRPC"| Q[("Dynamic Batcher<br/>max_batch=64, max_wait=15ms")]
  Q -->|"KEDA cron (18:30–22:30)<br/>+ queue_depth fallback"| GPU["resnet18-infer<br/>Deployment (1–2 pods, L4 trên 2 node)<br/>FP16 AMP + GPU preproc"]
  GPU -->|"Nhãn tuyến (p95 <= 150ms)"| C
```

- **Tại sao không scale bằng CPU:** Với tầng GPU và tầng chờ I/O, S2 đã chứng minh CPU policy giữ `cpu <= 0.15 < target 0.60` nên đứng yên (`scale_changes = 0`, `p95 = 185 s`). Tầng GPU kết hợp **cron schedule** (tránh cold start ở peak đã biết) và **queue_depth** (dự phòng spike bất thường).

---

## 5. GPU: loại nào, bao nhiêu, chia sẻ thế nào

- **Loại & số lượng:** **NVIDIA L4 (24 GB VRAM, Ada Lovelace `sm_89`)** — cùng kiến trúc với RTX 4060 Laptop GPU ở S1. Chạy **1 pod ở mức nền** (`20 giờ/ngày`) và **2 pod ở giờ cao điểm** (`4 giờ/ngày`), mỗi pod nhận **`nvidia.com/gpu: 1` (dedicated)** trên **2 GPU node tách biệt** (đảm bảo HA qua `topologySpreadConstraints`).
- **Vì sao `dedicated`:** SLO `150 ms` nhạy cảm với tail latency; `time-slicing` gây nhiễu giữa các workload chia sẻ SM, còn `MIG` **không được hỗ trợ trên L4**.
- **Chia sẻ giữa các team:** Nếu dùng chung cluster đa nhóm, tách namespace và áp **Kueue ClusterQueue/LocalQueue**: đảm bảo quota tối thiểu 2 GPU cho production LogiX-VN trong khung 18:30–22:30, phần thời gian còn lại GPU rảnh (hoặc node khác) nhường cho job train offline có thể bị preempt.

---

## 6. Manifest (`submission/s3/manifests/`)

3 file YAML cho tầng `resnet18-infer` (`kind: Deployment`, thống nhất với `design.yaml`):
- [deployment.yaml](manifests/deployment.yaml):
  - `nvidia.com/gpu: 1` (số nguyên), `nodeSelector` + `tolerations` chọn đúng GPU node;
  - `topologySpreadConstraints` rải đều pod theo `kubernetes.io/hostname` để 2 replica không rơi vào cùng 1 node;
  - `startupProbe` (`/readyz`, tối đa `12 × 5 s = 60 s`) bảo vệ pod trong lúc load model/warmup; `readinessProbe` (`/readyz`) chỉ mở traffic khi model sẵn sàng; `livenessProbe` (`/healthz`) chỉ kiểm tra deadlock sau khi startup xong.
- [service.yaml](manifests/service.yaml): `Service` ClusterIP cổng 8000.
- [keda-scaledobject.yaml](manifests/keda-scaledobject.yaml): Kết hợp **cron trigger (`18:30–22:30`)** pre-scale lên 2 replica trước giờ cao điểm và **prometheus `queue_depth` trigger** làm fallback. Lưu ý kỹ thuật: với `minReplicaCount: 1`, KEDA `cooldownPeriod` chỉ áp dụng khi scale về `0`; việc giữ ổn định khi scale-down `2 → 1` do HPA **`advanced.horizontalPodAutoscalerConfig.behavior.scaleDown.stabilizationWindowSeconds: 300`** đảm nhiệm.

---

## 7. Khi nó hỏng

1. **Camera gửi JPEG hỏng hoặc CPU decode JPEG trên `api-gateway` nghẽn khi burst > 2,000 req/s:**
   - *Phát hiện:* CPU `api-gateway > 80%`, `queue_depth > 200`, hoặc HTTP `400/429` tăng.
   - *Phản ứng:* Kiểm tra magic bytes / kích thước file trước khi decode để loại ảnh lỗi (`400`); scale ngang `api-gateway` theo concurrency (giữ 4–6 worker/pod theo S2 `s = 0.121`) và kích hoạt backpressure (`429`) khi queue vượt ngưỡng SLO.
2. **Pod GPU thứ 2 scale-up chậm (15 s nếu node sẵn, vài phút nếu dựng GPU node mới) hoặc nhận traffic khi chưa warmup:**
   - *Phát hiện:* `p95 > 100 ms` hoặc `503` khi scale-up, `Ready replicas < Desired`.
   - *Phản ứng:* Dùng KEDA cron pre-scale trước `18:30` để tránh scale phản ứng ngay lúc peak; `startupProbe` + `readinessProbe` (`/readyz`) chặn traffic cho tới khi warmup FP16 xong; HPA `scaleDown.stabilizationWindowSeconds: 300` ngăn hạ pod quá sớm giữa các đợt tải.
3. **Lỗi phần cứng GPU node hoặc treo kernel khi dynamic batching:**
   - *Phát hiện:* `livenessProbe` (`/healthz`) fail, `OOMKilled`, hoặc DCGM báo XID error / VRAM chạm ngưỡng.
   - *Phản ứng:* `topologySpreadConstraints` giữ 2 replica trên 2 node độc lập nên replica còn lại vẫn gánh được tải `2,000 rps` (HA); khóa cứng `max_batch_size = 64` để tránh OOM và tự động restart pod lỗi.

---

## 8. Chi phí và các phương án rẻ hơn

- **Chi phí GPU hiện tại (L4 dedicated `$0.80/GPU-giờ`):**
  - Tối thiểu (1 GPU × 24h): `24 GPU-giờ/ngày` (`$19.20/ngày`).
  - Thực tế có cao điểm 4 giờ/ngày (20h × 1 GPU + 4h × 2 GPU): **`28 GPU-giờ/ngày`** (`$22.40/ngày`).
  - Với trung bình `500 req/s × 86,400 s = 43.2 triệu req/ngày` → **`$0.00052 / 1,000 requests`** *(chỉ tính riêng chi phí GPU compute; chưa gồm CPU node cho `api-gateway`, băng thông mạng và monitoring)*.
- **Hai phương án rẻ hơn & cái giá phải trả:**
  1. **Bỏ replica HA chạy đúng 1 GPU (hoặc dùng 1 GPU L4 chia sẻ qua MPS/time-slicing với workload nội bộ khác):** Vì 1 GPU L4 đã dư gánh `2,000 rps`, có thể giảm chi phí GPU từ `28 GPU-giờ` xuống `24 GPU-giờ/ngày` (hoặc ~`12 GPU-giờ` quy đổi nếu chia sẻ MPS 50%). *Cái giá phải trả:* mất dự phòng HA khi node chết/rolling update (nếu 1 GPU sập sẽ gián đoạn toàn bộ 100 trạm; còn MPS có rủi ro nhiễu tail latency).
  2. **Chạy ResNet-18 lượng tử hóa INT8 (ONNX Runtime / OpenVINO) trực tiếp trên CPU node (hoặc T4 Spot `$0.35/GPU-giờ`):** Với ảnh nhỏ 64×64, ResNet-18 INT8 có thể chạy trên cụm CPU không cần GPU chuyên dụng. *Cái giá phải trả:* cần nhiều vCPU hơn cho tầng infer, tail latency `p95` khó kiểm soát sát mức ~`8–25 ms` như GPU, và Spot GPU có nguy cơ bị thu hồi đột ngột giữa giờ cao điểm.
