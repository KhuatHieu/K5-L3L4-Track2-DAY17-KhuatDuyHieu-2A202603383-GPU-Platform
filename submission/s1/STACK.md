# S1 · GPU Stack (`submission/s1/STACK.md`)

## 1. Chuỗi stack từ phần cứng đến framework (theo `results/env.json`)

```text
[Framework / App]  Python 3.15.2 · PyTorch 2.15.0+cu132
        │
[DL Libraries]     cuDNN 9.2.6 (92600) · cuBLAS / CUDA Math Libs
        │
[CUDA Runtime]     CUDA Runtime 13.2 (đi kèm wheel PyTorch)
        │
[GPU Driver]       NVIDIA Driver 620.73.04 (libcuda.so + kernel module trên Linux 7.3.6-300.fc45.x86_64)
        │
[Hardware]         NVIDIA GeForce RTX 4060 Laptop GPU (8188 MiB VRAM · Ada Lovelace · Compute Capability 8.9 / sm_89)
                   CPU: x86_64 (22 vCPUs)
```

---

## 2. Trả lời 2 câu hỏi

### Câu 1: Một wheel PyTorch build cho CUDA mới hơn mức driver hỗ trợ sẽ báo lỗi gì, và lỗi đó nằm ở tầng nào?

- **Lỗi báo ra:** `CUDA driver version is insufficient for CUDA runtime version` (mã lỗi CUDA `cudaErrorInsufficientDriver` = `35`). Trong PyTorch, khi khởi tạo CUDA (ví dụ gọi `.to("cuda")` hoặc `torch.cuda.init()`), chương trình sẽ ném `RuntimeError` với thông báo trên (hoặc `torch.cuda.is_available()` trả về `False` và không dùng được GPU).
- **Lỗi nằm ở tầng nào:** Lỗi nằm ở **ranh giới giữa tầng CUDA Runtime (user-space, được đóng gói trong wheel PyTorch) và tầng NVIDIA GPU Driver (`libcuda.so` / kernel driver)**.
- **Giải thích ngắn:** NVIDIA Driver hỗ trợ **tương thích ngược** (*backward compatibility* — driver mới chạy được CUDA runtime cũ hơn), nhưng **không hỗ trợ tương thích xuôi** (*forward compatibility* — CUDA runtime mới yêu cầu phiên bản driver tối thiểu tương ứng, trừ trường hợp đặc biệt có gói `cuda-compat` trên môi trường server/datacenter được hỗ trợ).

### Câu 2: Một image chỉ build cho `sm_90` chạy trên GPU của bạn sẽ ra sao?

- **Điều gì xảy ra:** GPU trên máy này là **RTX 4060 Laptop GPU**, thuộc kiến trúc Ada Lovelace có Compute Capability là **`8.9` (`sm_89`)**, thấp hơn `9.0` (`sm_90` — Hopper).
- **Hành vi khi chạy:** Image sẽ **không chạy được kernel CUDA** trên máy này và báo lỗi:
  `CUDA error: no kernel image is available for execution on the device` (`cudaErrorNoKernelImageForDevice`), thường kèm cảnh báo của PyTorch rằng GPU với capability `sm_89` không tương thích với bản build hiện tại.
- **Giải thích ngắn:** Mã máy GPU (SASS) biên dịch riêng cho `sm_90` không tương thích ngược xuống `sm_89`. Ngay cả khi image có nhúng mã trung gian PTX cho `compute_90`, driver cũng chỉ có thể JIT-compile PTX lên kiến trúc **cao hơn hoặc bằng** (`>= 9.0`), chứ không thể hạ xuống `sm_89`.
