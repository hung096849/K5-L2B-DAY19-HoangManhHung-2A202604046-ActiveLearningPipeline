# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` (COCO), dùng chung cho mọi vòng: 50 epoch, imgsz 640, `freeze=23`.
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`) 30 ảnh, 101 box: `car` 81, `truck` 10, `pedestrian` 10.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do** Dùng 20 ảnh do `python3 tools/al.py init --seed 42` gợi ý, giữ nguyên danh sách `selections/round0.txt`. Seed trải đều các đoạn ghi, nên vòng 0 phủ nhiều bối cảnh và không thiên về một đoạn nào.

- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có) Pickup có giá nóc: gán `car`, box tính cả giá nóc. Chọn ngẫu nhiên giúp vòng 0 làm mốc so sánh công bằng với các ảnh mô hình tự chọn.

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.511 | 0.704 | 0.683 | 0.693 | 0.751 | 0.106 | 0.678 |
| round0 | 20 | 0.485 | 0.750 | 0.683 | 0.715 | 0.790 | 0.111 | 0.553 |
| round1 | 35 | 0.488 | 0.740 | 0.703 | 0.721 | 0.779 | 0.075 | 0.610 |
| round2 | 50 | 0.498 | 0.725 | 0.733 | 0.729 | 0.788 | 0.066 | 0.639 |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 62 / 3 / 0 / 4 / 6 | d19_086 (0,908), d19_085 (0,900), d19_191 (0,894) — Ảnh có nhiều xe nhỏ ở xa, đạt ngưỡng 16px, có nhiều xe khó phân biệt như car, truck |
| round2 | 15 / 15 | 39 / 0 / 1 / 5 / 2 | d19_286 (0,782), d19_012 (0,778), d19_206 (0,693) — Ảnh có nhiều xe nhỏ ở xa, đạt ngưỡng 16px, có nhiều xe khó phân biệt như car, truck |

Nếu đã hoàn thành vòng 3, thêm một dòng vào bảng.

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có) car tăng từ 0,751 lên 0,788.
truck giảm từ 0,106 xuống 0,066, còn pedestrian giảm từ 0,678 xuống 0,639. mAP50 vẫn thấp hơn baseline (0,498 so với 0,511), nhưng recall cao hơn (0,733 so với 0,683).
- Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao? car có nhiều dữ liệu nhất: 81 box test và 129 box train. truck có ít dữ liệu: chỉ 17 box train.
- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi) Số liệu round2 (IoU 0,5, conf ≥ 0,25): bỏ sót — `pedestrian` d19_253 (2 người cao 17–19 px), d19_266 (2 người); `truck` d19_170 (4 xe tải bị đoán `car`). Nhận nhầm — `truck` trên xe con ở d19_037, d19_070, d19_184, d19_220; `truck` FP = 11, `car` FP = 16, `pedestrian` FP = 1. Giả thuyết: d19_170: 4 xe tải bị đoán là car. Có thể do hình dáng giống xe con hoặc vì quá ít mẫu truck. d19_037, d19_070: xe con bị đoán là truck. Đó có phải xe to như SUV hay pickup không? d19_253: người cao 17–19 px, sát ngưỡng. Vật nhỏ thì IoU khó đạt 0,5.
- Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0? Vòng 0: 41 box trên 20 ảnh, khoảng 2 box mỗi ảnh.
Vòng 1: 69 box trên 15 ảnh, khoảng 4,6 box mỗi ảnh.
Như vậy mô hình chọn ảnh đông xe hơn, nhưng lại ít truck và pedestrian: vòng 1 chỉ có 6 truck và 2 pedestrian.

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào? Bộ test nhỏ: chỉ có 10 truck và 10 pedestrian, nên một vật đúng hay sai làm recall của lớp đó lệch 10%. Ba đoạn ghi cũng không đủ đại diện cho thời tiết, ban đêm hay khu vực khác.
- Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ? Nếu có thêm hai giờ, tôi sẽ chạy vòng 3,chọn ảnh theo lớp hiếm để có thêm truck và pedestrian, chạy nhiều seed để đo độ dao động. Thử yolo26s hoặc bỏ freeze, nhưng giữ kết quả riêng và không dùng điểm test để chọn cấu hình
