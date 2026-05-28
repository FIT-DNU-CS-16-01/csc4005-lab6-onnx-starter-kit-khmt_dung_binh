# CSC4005 Lab 6 Report – Export ONNX + Consistency Test + Benchmark

## 1. Thông tin nhóm

| STT | Họ tên | Mã sinh viên | Lớp |
|:---:|---|---|---|
| 1 | Lê Tuấn Dũng | 1771020189 | KHMT 17-01 |
| 2 | Nguyễn Hòa Bình | 1671040004 | KHMT 16-01 |

- Link GitHub repo: https://github.com/FIT-DNU-CS-16-01/csc4005-lab6-onnx-starter-kit-khmt_dung_binh.git
- Link checkpoint hoặc mô tả checkpoint sử dụng: `checkpoints/best_model.pt` (327.4 MB) – checkpoint ViT-B/16 đã train từ Lab 5
- Link file ONNX nếu không commit trực tiếp: File ONNX (~327.7 MB) lưu tại Google Drive (không commit lên GitHub do quá lớn)

## 2. Mô tả mô hình đầu vào

| Nội dung | Giá trị |
|---|---|
| Bài toán | Smart Campus Scene Classification |
| Dataset | MIT Indoor Scenes 67 subset (5 lớp) |
| Số lớp | 5 |
| Classes | classroom, computerroom, library, corridor, office |
| Model PyTorch | ViT-B/16 (torchvision `vit_b_16`) |
| Checkpoint | `checkpoints/best_model.pt` (327.4 MB) |
| Image size | 224×224 |
| Train mode từ lab trước | head_only |

## 3. Export ONNX

| Thông số | Giá trị |
|---|---|
| ONNX path | `outputs/vit_smartcampus.onnx` |
| Opset | 17 |
| Dynamic batch | yes |
| Input name | input |
| Output name | logits |
| Model size | 327.72 MB |

**Lưu ý kỹ thuật:** Với PyTorch 2.6+, cần thêm `torch.backends.mha.set_fastpath_enabled(False)` trước khi export để tránh lỗi `aten::_native_multi_head_attention` không được hỗ trợ bởi ONNX exporter. Đây là do ViT sử dụng `nn.MultiheadAttention` và PyTorch 2.6 mặc định dùng fast path gọi operator nội bộ không tương thích với ONNX.

Lệnh đã chạy:

```bash
conda activate deep_learning
python -m src.export_onnx \
  --checkpoint checkpoints/best_model.pt \
  --onnx_path outputs/vit_smartcampus.onnx \
  --model_name vit_b_16 \
  --img_size 224 \
  --opset 17 \
  --dynamic_batch
```

Kết quả: Export thành công, ONNX checker pass (`status: exported_and_checked`).

## 4. Consistency Test

| Metric | Giá trị |
|---|---:|
| passed | true |
| num_samples | 32 |
| batch_size | 8 |
| max_abs_diff | 4.71e-06 |
| mean_abs_diff | 1.09e-06 |
| pred_match_rate | 1.0 |
| atol | 1e-4 |
| rtol | 1e-3 |

Lệnh đã chạy:

```bash
python -m src.consistency_test \
  --checkpoint checkpoints/best_model.pt \
  --onnx_path outputs/vit_smartcampus.onnx \
  --data_dir data/mit_indoor_smartcampus_5 \
  --num_samples 32 \
  --batch_size 8 \
  --atol 1e-4 \
  --rtol 1e-3
```

**Nhận xét:**

- **PyTorch và ONNX có nhất quán không?** Có. Consistency test pass hoàn toàn. `pred_match_rate = 1.0` cho thấy 100% các mẫu test (32 ảnh thật từ dataset) đều cho cùng nhãn dự đoán giữa PyTorch và ONNXRuntime.
- **Sai khác lớn hay nhỏ?** Rất nhỏ. `max_abs_diff = 4.71e-06` (nhỏ hơn ngưỡng `atol = 1e-4` khoảng 21 lần). Sai khác trung bình chỉ ~1.09e-06, cho thấy các logits giữa hai runtime gần như giống hệt nhau.
- **Sai khác này có làm thay đổi nhãn dự đoán không?** Không. Sự khác biệt ở mức 10⁻⁶ là do sai số floating-point giữa các runtime khác nhau (PyTorch dùng ATen kernels, ONNXRuntime dùng graph optimization riêng), hoàn toàn không ảnh hưởng đến kết quả argmax.

## 5. Benchmark

Benchmark chạy trên **CPU** với warmup=10 và repeat=50.

| Runtime | Batch size | Mean latency (ms) | Median latency (ms) | P95 latency (ms) | Throughput (img/s) | Model size (MB) |
|---|---:|---:|---:|---:|---:|---:|
| PyTorch | 1 | 152.07 | 141.99 | 194.50 | 6.58 | 327.37 |
| ONNXRuntime | 1 | 116.80 | 116.77 | 121.43 | 8.56 | 327.72 |
| PyTorch | 4 | 503.75 | 484.16 | 583.95 | 7.94 | 327.37 |
| ONNXRuntime | 4 | 476.51 | 468.81 | 516.85 | 8.39 | 327.72 |
| PyTorch | 8 | 928.18 | 912.65 | 1014.85 | 8.62 | 327.37 |
| ONNXRuntime | 8 | 943.34 | 928.39 | 1008.68 | 8.48 | 327.72 |

Lệnh đã chạy:

```bash
python -m src.benchmark \
  --checkpoint checkpoints/best_model.pt \
  --onnx_path outputs/vit_smartcampus.onnx \
  --data_dir data/mit_indoor_smartcampus_5 \
  --batch_sizes 1 4 8 \
  --warmup 10 \
  --repeat 50
```

## 6. Phân tích kết quả

### 1. ONNXRuntime có nhanh hơn PyTorch không?

**Có, ở batch size nhỏ (1 và 4), ONNXRuntime nhanh hơn rõ rệt:**

- **Batch size 1:** ONNXRuntime nhanh hơn ~23% (116.8 ms vs 152.1 ms mean latency). Đây là mức cải thiện đáng kể cho tình huống inference từng ảnh.
- **Batch size 4:** ONNXRuntime nhanh hơn ~5.4% (476.5 ms vs 503.7 ms). Mức chênh lệch giảm dần khi batch size tăng.
- **Batch size 8:** ONNXRuntime **chậm hơn nhẹ** (~1.6%), hai runtime gần như ngang nhau (943.3 ms vs 928.2 ms).

Lý do: ONNXRuntime tối ưu hóa graph (operator fusion, memory planning) mang lại lợi ích rõ nhất khi overhead per-inference chiếm tỷ trọng lớn (batch nhỏ). Khi batch tăng, bottleneck chuyển sang compute thuần, nơi PyTorch cũng đã tối ưu tốt.

### 2. Batch size ảnh hưởng thế nào đến latency và throughput?

- **Latency tăng gần tuyến tính** khi batch size tăng: PyTorch từ 152ms (bs=1) → 504ms (bs=4) → 928ms (bs=8). Tỷ lệ tăng ~3.3x và ~6.1x so với bs=1, cho thấy có chút hiệu quả batching (không hoàn toàn 4x và 8x).
- **Throughput tăng khi batch lớn hơn** nhờ amortize overhead: PyTorch từ 6.58 img/s (bs=1) → 7.94 img/s (bs=4) → 8.62 img/s (bs=8). ONNXRuntime cũng tương tự nhưng throughput ổn định hơn (~8.4–8.6 img/s).

### 3. Vì sao cần warm-up trước khi đo benchmark?

Warm-up (10 lần) giúp loại bỏ các yếu tố ảnh hưởng lần chạy đầu tiên:
- **PyTorch:** JIT compilation, lazy initialization, CPU cache cold start.
- **ONNXRuntime:** Graph optimization, session initialization, memory allocation.
- **Hệ điều hành:** CPU scheduling, memory paging ban đầu.

Nếu không warm-up, latency các lần đầu có thể cao gấp 2–3 lần bình thường, làm sai lệch kết quả mean và p95.

### 4. Vì sao không nên chỉ đo một lần rồi kết luận?

Kết quả inference đơn lẻ bị ảnh hưởng bởi nhiều yếu tố ngẫu nhiên: CPU load từ tiến trình nền, memory bandwidth, OS scheduling. Với 50 lần repeat, ta có:
- **Mean**: ước lượng trung bình ổn định.
- **Median**: không bị ảnh hưởng bởi outlier (vài lần chạy bất thường chậm).
- **P95**: cho biết worst-case trong đa số trường hợp. P95 của PyTorch (194.5ms ở bs=1) cao hơn nhiều so với median (142ms), cho thấy variance khá lớn. ONNXRuntime P95 (121.4ms) rất gần median (116.8ms), cho thấy latency ổn định hơn — một ưu điểm quan trọng cho production.

### 5. Nếu triển khai lên CPU/edge device, bạn chọn batch size nào? Vì sao?

Tùy thuộc kịch bản:
- **Real-time (từng ảnh):** Chọn **batch size 1 + ONNXRuntime**. Latency ~117ms (< 150ms, chấp nhận được cho ứng dụng gần real-time). ONNXRuntime cũng ổn định hơn (P95 chỉ 121ms vs PyTorch 194ms).
- **Xử lý theo lô (offline):** Chọn **batch size 4 hoặc 8**. Throughput cao hơn (~8.4–8.6 img/s) giúp xử lý nhanh hơn khi có nhiều ảnh chờ. Batch size 8 cho throughput tốt nhất nhưng latency per-batch gần 1 giây.

## 7. Liên hệ triển khai thực tế

**ONNX giúp gì trong triển khai mô hình?** ONNX là format trung gian chuẩn hóa, giúp tách biệt mô hình khỏi framework huấn luyện (PyTorch). Khi triển khai, ta không cần cài PyTorch (nặng, nhiều dependency) mà chỉ cần ONNXRuntime — nhẹ hơn, tối ưu cho inference, hỗ trợ đa nền tảng (CPU, GPU, mobile, edge). Điều này đặc biệt quan trọng khi deploy lên server production hoặc thiết bị nhúng.

**Consistency test giúp phát hiện lỗi gì?** Test này phát hiện các lỗi "thầm lặng" mà export thành công nhưng output sai: checkpoint không khớp kiến trúc, preprocessing khác nhau giữa hai pipeline, quên `model.eval()` (dropout vẫn hoạt động), sai dynamic axes hoặc input shape. Đặc biệt, nếu `pred_match_rate < 1.0`, mô hình ONNX đang dự đoán sai so với PyTorch — đây là lỗi nghiêm trọng cần khắc phục trước khi deploy.

**Benchmark giúp ra quyết định kỹ thuật như thế nào?** Benchmark cung cấp dữ liệu khách quan để quyết định: chọn runtime nào (PyTorch hay ONNX), batch size bao nhiêu, có đáp ứng SLA về latency không. Ví dụ, nếu hệ thống yêu cầu phản hồi dưới 200ms, benchmark cho thấy ONNXRuntime bs=1 (117ms) đạt yêu cầu nhưng PyTorch bs=1 (152ms, P95=194ms) có thể rủi ro.

**Nếu đưa vào Smart Campus thật, còn cần kiểm thử gì?** Cần thêm: (1) stress test với nhiều request đồng thời; (2) test với ảnh thật từ camera (lighting, angle khác nhau); (3) monitoring latency liên tục trong production; (4) test memory leak khi chạy dài hạn; (5) test tương thích phần cứng cụ thể (edge device, Jetson, Raspberry Pi); (6) A/B test giữa các model version.

## 8. Kết luận

- **Export ONNX thành công:** Mô hình ViT-B/16 với 5 lớp đã được export sang ONNX (opset 17, dynamic batch) thành công. Cần lưu ý thêm bước `torch.backends.mha.set_fastpath_enabled(False)` khi dùng PyTorch 2.6+.
- **Consistency test pass:** `pred_match_rate = 1.0`, `max_abs_diff = 4.71e-06` — sai khác cực nhỏ, hoàn toàn do floating-point arithmetic, không ảnh hưởng kết quả phân loại.
- **Runtime nhanh hơn:** ONNXRuntime nhanh hơn PyTorch ở batch size 1 (~23%) và batch size 4 (~5.4%). Ở batch size 8, hai runtime gần như ngang nhau. Đặc biệt, ONNXRuntime có latency ổn định hơn (P95 gần median), rất quan trọng cho production.
- **Bài học chính:** Mô hình "chạy được trong notebook" chưa đủ để triển khai. Cần export, kiểm tra consistency, và benchmark có hệ thống. Không đo thì không kết luận — kết quả benchmark phụ thuộc vào hardware, batch size, runtime version và nhiều yếu tố khác. ONNXRuntime không phải lúc nào cũng nhanh hơn, nhưng nó mang lại lợi ích về tính ổn định, dễ triển khai và độc lập framework.
