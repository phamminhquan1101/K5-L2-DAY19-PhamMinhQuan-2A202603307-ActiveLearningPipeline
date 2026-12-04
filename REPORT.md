# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` (COCO pretrained), dùng chung cho baseline và cả 3 vòng; 50 epoch, imgsz 640, `freeze=23`, seed 19.
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`) 30 ảnh — car: 83 box · truck: 6 box · pedestrian: 5 box (tổng 94 box)
- **Cách tôi chọn 20 ảnh vòng 0 và lý do** Sinh danh sách gốc bằng `init --seed 111`, sau đó rà tay để phủ đều các đoạn ghi và tránh các khung hình sát nhau. Kết quả: 3 ảnh mỗi đoạn R01, R02, R03, R07, R08, R09 và 2 ảnh đoạn R10 (tổng 20). Lý do: chưa có model nên ưu tiên đa dạng bối cảnh cho tập train đầu, thay vì dồn vào bốn đoạn lớn (60 ảnh/đoạn) mà bỏ ba đoạn nhỏ (6 ảnh/đoạn). Test nằm ở các đoạn riêng R04, R05, R06 nên không trùng bối cảnh với train.
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có) Áp dụng đúng `docs/GUIDELINE.md`. Các quyết định tôi ghi lại ở vòng 1 và 2 (nhãn vẽ tay, ngoài pre-label): d19_043 đổi một xe từ `car` sang `truck` (nhìn là xe tải, không phải xe con); d19_191 và d19_196 thêm box `truck` mà model bỏ sót; d19_181 xóa một box trùng; d19_039 và d19_048 là đường trống nên để 0 box. Khi pre-label vẽ box lỏng (ví dụ d19_052, d19_159) tôi kéo cạnh trên cho sát thân xe.

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model    | Ảnh train | mAP50 | Precision | Recall |    F1 | AP50 car | AP50 truck | AP50 pedestrian |
| -------- | ---------: | ----: | --------: | -----: | ----: | -------: | ---------: | --------------: |
| baseline |          0 | 0.588 |     0.745 |  0.777 | 0.760 |    0.819 |      0.254 |           0.691 |
| round0   |         20 | 0.681 |     0.823 |  0.840 | 0.832 |    0.922 |      0.510 |           0.611 |
| round1   |         35 | 0.673 |     0.781 |  0.872 | 0.824 |    0.911 |      0.389 |           0.719 |
| round2   |         50 | 0.750 |     0.786 |  0.862 | 0.822 |    0.921 |      0.669 |           0.660 |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng  | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| ------ | --------------------------------------------: | ------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| round1 |                                       15 / 15 | 57 / 6 / 1 / 1 / 1                                | **d19_243** (uncertainty 0,9346, cao nhất vòng): cảnh ngược sáng lúc hoàng hôn, 7 xe nhưng phần lớn nhỏ và ở xa quanh ngã tư, một số xe bị tối/chói nên confidence thấp trên nhiều box. **d19_238** (0,8999): cảnh nắng gắt có 2 xe lớn sát camera (SUV bị cắt mép trái ảnh, BMW chính giữa), 3 xe nhỏ ở xa bên phải và 1 người đi bộ gần cột đèn; sự pha trộn kích thước và lớp khiến model phân vân. Cả hai ảnh đều có 7–8 box ở ngưỡng conf 0,05, tức nhiều dự đoán yếu.  |
| round2 |                                       15 / 15 | 39 / 1 / 0 / 1 / 0                                | **d19_101** (uncertainty 0,7393, cao nhất vòng; dùng `results/round1/scores.csv`): đường dân cư tối, nhiều bóng cây và nắng loang, xe đỗ ở mép phải và xe xa ở giữa bị che một phần nên model phân vân (6 box ở ngưỡng conf 0,05 nhưng chỉ 3 xe thật). **d19_039** và **d19_048** (0,5000, 0 box ở ngưỡng 0,05): model không dự đoán box nào nên điểm bất định bằng đúng 0,5; sau khi soát, cả hai ảnh để 0 box trong `labels/round2.xml`. Ảnh 039 là đường trống không có xe. |

Nếu đã hoàn thành vòng 3, thêm một dòng vào bảng.

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có) mAP50 tăng từ 0,588 (baseline, 0 ảnh train) lên 0,750 (round2, 50 ảnh), tức +0,162. Theo lớp: car 0,819 → 0,921 (+0,102), truck 0,254 → 0,669 (+0,415), pedestrian 0,691 → 0,660 (−0,031). Đường đi không đơn điệu: round1 giảm nhẹ so với round0 (0,681 → 0,673) vì AP50 truck tụt 0,510 → 0,389 trong khi recall tăng (0,840 → 0,872); round2 phục hồi truck lên 0,669. Số liệu giữ nguyên, không chỉnh.
- Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao? Truck cải thiện nhiều nhất vì baseline COCO không có lớp này theo định nghĩa của bài (xe tải thùng, đầu kéo, van chở hàng thân kín) nên gần như học lại từ đầu; ở round2 truck còn 4/6 box bị bỏ sót (recall 0,333, tp = 2, giống round0), nên AP50 tăng chủ yếu nhờ xếp hạng confidence tốt hơn chứ chưa phải bắt thêm xe. Pedestrian là lớp kém nhất và là lớp duy nhất thấp hơn baseline: round2 có precision 0,375 (3 TP, 5 FP), tức nhiều dự đoán người không có trong nhãn. Hai lớp này chỉ có 6 và 5 box trong test nên chênh lệch vài box đã làm AP dao động mạnh, không nên diễn giải như xu hướng chắc chắn. Car ổn định ở ~0,92 nhờ có nhiều mẫu (83 box test).
- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi) **Bỏ sót (FN):** d19_168, nhãn test có một `truck` (73–136 × 151–191) mà round2 không dự đoán gì ở vị trí này (round0 dự đoán nhầm thành `car` conf 0,33, baseline COCO có truck conf 0,50). Giả thuyết: xe tải tối màu, đứng sát một xe trắng phía trước nên bị che một phần, lại là loại ít gặp trong 50 ảnh train (truck ít mẫu). **Nhận nhầm (FP):** d19_024, round2 dự đoán `car` conf 0,80 tại (274–322 × 150–170) trong khi nhãn test là `truck` ở gần như cùng vị trí (274–320 × 149–170), nên vừa thành 1 FP vừa thành 1 FN. Giả thuyết: nhầm lớp car↔truck do hình dạng ranh giới giữa pickup/van và xe tải nhỏ, theo `GUIDELINE.md` mục "Pickup hay truck?" vốn dễ gây mơ hồ. Một FP khác đáng chú ý: d19_266, `pedestrian` conf 0,78 tại (346–364 × 134–184) không khớp nhãn nào; trong ảnh có nhóm người đứng cạnh xe đang mở cốp, có thể là nhãn test chưa phủ hoặc ranh giới ≥16 px, tôi chưa kiểm lại nhãn ảnh này.
- Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0? Vòng 0 tôi chọn đều theo đoạn (3 ảnh mỗi đoạn, trải cả đoạn nhỏ R02, R09, R10). Model thì dồn vào các đoạn lớn: round1 gồm R07 ×6, R03 ×4, R08 ×3, R01 ×1, R10 ×1, không có R02/R09; round2 gồm R08 ×5, R01 ×4 và còn lại rải rác. Nhiều ảnh model chọn là khung hình liền kề (d19_052/053, d19_229/230), tức cùng một cảnh khó, ít đa dạng hơn lựa chọn thủ công. Điểm bất định cao nằm ở cảnh nhiều xe nhỏ ở xa hoặc ngược sáng (ví dụ d19_243, 0,935). Bù lại model chọn đúng chỗ cần sửa: ở vòng 1 tôi phải sửa 9 trên 65 box pre-label (57 giữ), và ảnh d19_196 ở vòng 2 có truck mà model bỏ sót.

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào? Test chỉ có 30 ảnh từ 3 đoạn (R04, R05, R06; 10 ảnh mỗi đoạn), 94 box, trong đó truck 6 và pedestrian 5. Với số mẫu này, một box đổi từ TP sang FN đã làm AP50 của lớp đó dịch hàng chục phần trăm: truck có cùng 2 TP/1 FP/4 FN ở round0 và round2 nhưng AP50 lần lượt là 0,510 và 0,669. Vì vậy tôi chỉ kết luận chắc chắn cho lớp car; với truck và pedestrian chỉ coi là xu hướng. Mỗi cấu hình chạy một lần (seed 19), không có khoảng tin cậy, và test chỉ gồm các cảnh ở ba đoạn nên chưa chứng minh được khả năng tổng quát sang bối cảnh khác.
- Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ? Tôi dừng ở vòng 2 (50 ảnh train) vì rubric chỉ yêu cầu 3 vòng (round0 → round2); vòng 3 là tuỳ chọn và không cộng điểm. Nếu có thêm hai giờ tôi sẽ: (1) chạy vòng 3 và thêm ảnh truck/pedestrian vào tập train vì hai lớp này yếu nhất; (2) mở rộng test lên thêm vài đoạn ghi để giảm nhiễu AP; (3) chạy lặp nhiều seed để có độ lệch chuẩn; (4) thử chọn ảnh theo bất định kèm điều kiện khác đoạn/khoảng cách thời gian để tránh các khung hình liền kề.
