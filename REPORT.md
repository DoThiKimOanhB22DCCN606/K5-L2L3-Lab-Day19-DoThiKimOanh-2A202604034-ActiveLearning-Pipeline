# Báo cáo Day 19 · Active learning

> **Công khai cách làm.** Mentor cho phép dùng agent cho bài này. Một AI agent (Claude Code) đã gán nhãn test và vòng 0, duyệt pre-label vòng 1 và 2, chạy train và soạn báo cáo. Agent nhìn ảnh phóng to để vẽ box, không dùng YOLO để gán test hay vòng 0. Nhãn chưa được người thứ hai kiểm chéo. "Tôi" trong báo cáo chỉ quy trình này.

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` (COCO). Mỗi vòng train lại từ weight này trên toàn bộ nhãn đã có, giữ nguyên `CONFIG` (50 epoch, ảnh 640, `freeze=23`, seed 19). Máy không có GPU nên cả ba vòng chạy `tools/train.py` trên CPU (torch 2.15.0, ultralytics 8.4.215), không dùng Colab.
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`) 30 ảnh, 103 box: `car` 81, `truck` 11, `pedestrian` 11. Bộ test được chốt và push trước khi chạy model lần đầu, sau đó không sửa.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do** Lấy danh sách gợi ý của `al.py init --seed 42` để phủ cả 7 đoạn ghi trong pool, rồi đổi 3 ảnh:
  - d19_047 → d19_008: 047 gần trùng 007, còn 008 là giao lộ đông xe.
  - d19_195 → d19_196: 195 gần như không có vật từ 16 px, còn 196 có `truck`.
  - d19_278 → d19_129: 278 gần như không có vật từ 16 px, còn 129 có dãy xe đỗ trong bóng râm.
  - Giữ d19_039 và d19_155 (0 box) làm ảnh nền. Tổng cộng 60 box: `car` 45, `truck` 7, `pedestrian` 8.
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có)
  - Nhà xe di động (RV) tự chạy → `truck` (test d19_272).
  - Đầu kéo đang nối thùng hoặc sàn → một box `truck` cho cả xe (test d19_042, train d19_172, d19_238).
  - Rơ-moóc lưới chở đồ làm vườn che kín xe kéo → không gán (d19_051, d19_075, d19_118, d19_167, d19_219, d19_230, d19_271).
  - Vật đo được khoảng 15 px trở xuống → bỏ, kể cả khi nhìn rõ là xe (test d19_068, d19_145, SUV đỏ ở d19_253; train d19_167, d19_188).
  - Vật bị che gần hết hoặc không chắc lớp → bỏ (test d19_170, d19_266; train d19_129 xe bên trái trong bóng tối, d19_137 và d19_249 người bị che).
  - d19_086 có một người sau cột đèn, không rõ đang đứng hay đạp xe → bỏ.
  - Van nhìn từ phía trước, không thấy thân → `car` (d19_086). Van thân kín → `truck` (d19_017, d19_019). Ảnh d19_017 tối nên lớp này chưa chắc chắn.

## 2. Kết quả từng phase

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.681 | 0.816 | 0.777 | 0.796 | 0.894 | 0.390 | 0.759 |
| round0 | 20 | 0.732 | 0.874 | 0.806 | 0.838 | 0.935 | 0.627 | 0.635 |
| round1 | 35 | 0.761 | 0.878 | 0.835 | 0.856 | 0.918 | 0.624 | 0.741 |
| round2 | 50 | 0.787 | 0.905 | 0.835 | 0.869 | 0.920 | 0.666 | 0.776 |

Số phát hiện đúng (TP) / nhận nhầm (FP) / bỏ sót (FN) ở độ tin cậy từ 0,25:

| Model | car | truck | pedestrian |
|---|---:|---:|---:|
| baseline | 68 / 7 / 13 | 6 / 9 / 5 | 6 / 2 / 5 |
| round0 | 71 / 5 / 10 | 5 / 4 / 6 | 7 / 3 / 4 |
| round1 | 74 / 5 / 7 | 5 / 5 / 6 | 7 / 2 / 4 |
| round2 | 74 / 7 / 7 | 4 / 1 / 7 | 8 / 1 / 3 |

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 48 / 10 / 1 / 7 / 6 | **d19_086** (0,934): 15 box từ độ tin cậy 0,05, xe đỗ san sát. Model vẽ thêm một `truck` gồm cả xe con và tòa nhà phía sau. **d19_271** (0,936): xe đỗ chồng nhau trong bóng râm. **d19_230** (0,832): rơ-moóc lưới bị nhận thành `car`. |
| round2 | 15 / 15 | 31 / 0 / 1 / 4 / 6 | **d19_207** (0,798): xe sau hàng rào cây, box ôm cả bụi cây. **d19_093** (0,728): xe buýt khớp nối bị nhận thành `truck`, lớp này không có trong bài. **d19_167** (0,600): rơ-moóc lưới lại bị nhận thành `car`, đồng thời sót một `truck` trắng bị cháy sáng. |

- **Vật bị sót phải thêm:** d19_263 (người đứng trong bóng râm), d19_172 và d19_238 (đầu kéo sau dãy xe đỗ), d19_206 (xe tải thùng sau hai người đi bộ).
- **Điểm bất định giảm:** 15 ảnh được chọn có điểm 0,73–0,94 ở vòng 1 và 0,45–0,80 ở vòng 2. Hai ảnh vòng 2 (d19_036, d19_057) có 0 box gợi ý. Tôi kiểm lại và giữ 0 box vì các xe đều dưới 16 px.

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có) Sau vòng 2, mAP50 tăng từ 0,681 lên 0,787, precision từ 0,816 lên 0,905, recall từ 0,777 lên 0,835. AP50 của `car` từ 0,894 lên 0,920, `truck` từ 0,390 lên 0,666, `pedestrian` từ 0,759 lên 0,776. Mức tăng của `pedestrian` quá nhỏ để kết luận với 11 box test. Riêng `car` đạt cao nhất ở vòng 0 (0,935), các vòng sau không vượt được.
- Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?
  - **Cải thiện nhiều nhất: `truck`** (+0,276 AP50), phần lớn ngay ở vòng 0. Baseline gọi nhiều pickup là `truck` (d19_037, d19_084, d19_184, d19_220), trái với guideline. Sau khi học quy ước "pickup là `car`", FP của `truck` giảm từ 9 xuống 1.
  - **Kém nhất cũng là `truck`** (0,666). Ở độ tin cậy 0,25, model vòng 2 chỉ bắt đúng 4/11, ít hơn baseline (6/11). Model thận trọng hơn chứ không tìm được nhiều xe tải hơn. Tập train chỉ có 17 box `truck` so với 128 box `car`, và không có RV. Bốn trong 17 box đó (d19_007, d19_051, d19_075, d19_118) là cùng một xe ở cùng giao lộ, nên dữ liệu thật còn ít đa dạng hơn.
  - **`pedestrian` giảm ở vòng 0** (0,759 → 0,635) rồi hồi phục. Vòng 0 chỉ có 8 box người, cả ba vòng có 17.
- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi)
  - **Bỏ sót, d19_272 (round2):** cả ba RV có nhãn `truck` đều sót. Với RV ở x 58–120, model có box khớp (IoU 0,82) nhưng gọi là `car` với độ tin cậy 0,29. Giả thuyết: train không có RV nào, và RV có cửa kính bên giống van chở người.
  - **Nhận nhầm, d19_253 (round2):** người đang đạp xe ở mép phải bị gọi là `pedestrian` với độ tin cậy 0,62. Giả thuyết: COCO gán `person` cho cả người đi xe đạp. Đầu phân loại giữ lại hàng trọng số đó, còn tập train gần như không có người đạp xe làm ví dụ âm. Baseline và vòng 0 cũng mắc lỗi này.
  - **Lỗi do ngưỡng nhãn, d19_253:** box `car` 0,74 ở x 314–361 là một chiếc SUV thật. Tôi đo khoảng 15 px nên không gán, còn model vẽ cao 17 px nên bị tính FP. Tôi không sửa nhãn test sau khi thấy kết quả.
- Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0? Vòng 0 trải đều 7 đoạn ghi, mỗi đoạn 2–4 ảnh, trung bình 3,0 box mỗi ảnh.
  - **Vòng 1:** model chỉ chọn từ bốn đoạn dài R01, R03, R07, R08. Ảnh đông xe hơn (4,4 box mỗi ảnh), nhiều xe đỗ và che khuất. Ba ảnh d19_051, d19_075, d19_118 là cùng một giao lộ, nên vẫn có phần trùng lặp.
  - **Vòng 2:** ảnh thưa hơn (2,4 box mỗi ảnh), thiên về ngược sáng và bóng râm, 6/15 ảnh từ R08.
  - Cách chọn này tìm đúng chỗ model nhầm (rơ-moóc, xe buýt) nhưng không chủ động tìm lớp hiếm.

## 5. Giới hạn

- Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào?
  - `truck` và `pedestrian` chỉ có 11 box mỗi lớp, nên một box đúng hoặc sai làm recall đổi khoảng 9 điểm phần trăm. Ba RV trong một ảnh d19_272 đã chiếm 27% số `truck`.
  - Các ảnh cùng đoạn ghi giống nhau về đường, ánh sáng và camera, nên số mẫu độc lập ít hơn 30. Kết quả không đại diện cho ban đêm, mưa hay thành phố khác.
  - Mỗi vòng chỉ train một seed. Chênh lệch 0,026–0,029 mAP50 giữa hai vòng liên tiếp có thể nằm trong mức nhiễu. Tôi chỉ tin hơn vào xu hướng giảm nhận nhầm `truck` so với baseline.
  - Không có nhánh đối chứng chọn ảnh ngẫu nhiên, nên tôi không kết luận được active learning tốt hơn chọn ngẫu nhiên. Phần tăng có thể chỉ do có thêm ảnh.
  - Cùng một agent gán cả test và train nên sai lệch trong cách hiểu guideline sẽ lặp ở cả hai bên và không hiện ra trong điểm số.
- Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ? Dừng sau vòng 2 vì đã đủ hai vòng bắt buộc, vòng 3 là tự chọn. Nếu có thêm hai giờ, tôi sẽ:
  1. Nhờ một người kiểm chéo nhãn, ưu tiên các ca ghi ở mục 1.
  2. Train một nhánh đối chứng với 30 ảnh chọn ngẫu nhiên và chạy 3 seed cho mỗi nhánh.
  3. Tìm thêm ảnh có `truck` và người đạp xe trong pool, rồi gán danh sách vòng 3 đã có sẵn.
