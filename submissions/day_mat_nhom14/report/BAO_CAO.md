# Phân loại mức độ bệnh võng mạc đái tháo đường (Diabetic Retinopathy) từ ảnh chụp đáy mắt (Đề tài 2.2 — day_mat)

## 1. Đặt vấn đề

**Câu hỏi nghiên cứu:** Phân loại mức độ bệnh võng mạc đái tháo đường (Diabetic Retinopathy) từ ảnh chụp đáy mắt bằng học sâu, có giải thích được (XAI)
**Câu hỏi nghiên cứu:** Phân loại mức độ bệnh võng mạc đái tháo đường (Diabetic Retinopathy) từ ảnh chụp đáy mắt bằng học sâu, có giải thích được (XAI)

**Ý nghĩa lâm sàng:** Tích hợp AI và kỹ thuật giải thích trực quan (Grad-CAM) giúp các cơ sở y tế tuyến dưới tầm soát nhanh với chi phí thấp, đồng thời cung cấp bằng chứng vùng tổn thương để bác sĩ dễ dàng kiểm chứng và đưa ra quyết định điều trị.

**Dataset:** Bộ dữ liệu A Brazilian Multilabel Ophthalmological Dataset (BRSET) 1.0.1 (https://www.kaggle.com/datasets/tanzinabdul/fundus-patientwise-split)
— Tổng quy mô: 16.266 ảnh chụp / 8.524 bệnh nhân độc lập.

---

## 2. Y văn đối chiếu (2 bài trong đề tài 2.2)

| Citekey | Phương pháp | Kết quả công bố |
|---|---|---|
| `dutta2026vgretfound` | RETFound (ViT foundation model) + vessel-graph learning + cross-modal fusion; BRSET chỉ dùng làm external validation độc lập | Accuracy 94,81% · F1 94,25% · MCC 93,09% · Kappa 92,94% |
| `khosravi2024external` | FastVit_SA12 và ResNet18; phân loại nguyên nhân xuất huyết võng mạc (traumatic vs. medical); BRSET là một trong các bộ dữ liệu external validation | ResNet18: Accuracy 94,66% |

### 2.1. Đọc kỹ full-text `dutta2026vgretfound` trước khi so sánh

Đọc lướt abstract dễ hiểu nhầm đây là một thí nghiệm “train trên BRSET rồi test trên BRSET” — thực ra **BRSET chỉ được dùng làm external validation độc lập, hoàn toàn không tham gia huấn luyện, không augmentation, không tinh chỉnh siêu tham số** . Quy trình được mô tả rất rõ:

- **Tập phát triển (development):** RFMiD (3.200 ảnh) + ODIR-5K (~10.000 ảnh), được harmonize về 6 lớp độc quyền: Normal, **Diabetic Retinopathy (DR)**, AMD, Pathological Myopia, Hypertensive Retinopathy, Other Retinal Diseases .

- **Tập external validation:** BRSET (16.266 ảnh), sau harmonize nhãn được lấy 20% stratified subset = 2.236 ảnh, trong đó chỉ có 209 ảnh thuộc lớp DR . Tập này **không hề được dùng để train, augmentation, hay model selection .**

- **Kiến trúc:** RETFound (retinal foundation model dựa trên ViT) học biểu diễn toàn cục; vessel-graph learning học cấu trúc mạch máu; cross-modal fusion kết hợp hai nguồn thông tin này trước khi đưa ra quyết định .

- **Đánh giá:** Báo cáo **mean ± SD** trên cùng một tập BRSET 20% cố định, qua nhiều lần khởi tạo mô hình độc lập — không phải chia lại fold trên BRSET .

**Điểm cần lưu ý:** DR chỉ là một trong 6 lớp, và trong tập external BRSET, DR chỉ chiếm 209/2.236 ảnh (~9,3%) . Vì vậy, con số F1 94,25% là macro/weighted F1 trên toàn bộ 6 lớp, không phải F1 riêng cho lớp DR. Đây là khác biệt căn bản so với một bài toán “phân loại mức độ DR” thuần túy (binary hoặc 5-class severity). Khi đối chiếu với kết quả của nhóm, cần tránh so sánh trực tiếp con số 94,25% với F1 của một mô hình chỉ phân loại DR.
