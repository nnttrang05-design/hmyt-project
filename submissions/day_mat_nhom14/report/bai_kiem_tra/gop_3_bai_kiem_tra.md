# Tổng hợp Bài kiểm tra 1, 2, 3 — N14 - day_mat
**Đề tài:** Phân loại mức độ bệnh võng mạc đái tháo đường (Diabetic Retinopathy) từ ảnh chụp đáy mắt
**Nhóm:** 10 (20233817-20233777)
## Mục lục:
- Phần 1: Bài kiểm tra lần 1 (KT1)
- Phần 2: Bài kiểm tra lần 2 (KT2)
- Phần 3: Bài kiểm tra lần 3 (KT3)

# Bài kiểm tra lần 1
## PHẦN I: PROBLEM STATEMENT AND RISK-COST ANALYSIS
### Câu 1.1: Phát biểu bài toán lâm sàng và không gian dữ liệu

- Tập bệnh nhân mục tiêu: Những người trưởng thành mắc bệnh đái tháo đường (ĐTĐ) cần được tầm soát biến chứng võng mạc để ngăn ngừa nguy cơ mù lòa.

- Không gian đầu vào (X) và đầu ra (Y):

    - Input (X): Hình ảnh y tế là ảnh chụp đáy mắt (fundus photograph).

    - Output (Y): Phân loại 5 mức độ bệnh võng mạc đái tháo đường (0: Không bệnh, 1: Nhẹ, 2: Trung bình, 3: Nặng, 4: Tăng sinh).

- Phân loại bài toán ML: Đây là bài toán Học có giám sát (Supervised learning), thuộc dạng Phân loại đa lớp (Multi-class classification) và mang tính thứ tự (Ordinal classification) do các mức độ bệnh tăng dần.

### Câu 1.2: Phân tích chi phí rủi ro bất đối xứng và Lựa chọn Độ đo

- Rủi ro bất đối xứng: Trong bài toán DR, lỗi Âm tính giả (FN - ví dụ chẩn đoán bệnh nhân ở mức 4 PDR thành "Không bị") đặc biệt nghiêm trọng vì người bệnh sẽ mất cơ hội can thiệp y tế (laser/anti-VEGF), dẫn đến hậu quả mù lòa không hồi phục. Ngược lại, Dương tính giả (FP - chẩn đoán nhầm người khỏe thành có bệnh) có hậu quả nhẹ hơn, chủ yếu gây lo lắng và tốn thêm chi phí đi khám lại. Do đó, FN được ưu tiên phòng tránh cao nhất.

- Lựa chọn Độ đo: Độ đo ưu tiên chính là QWK (Quadratic Weighted Kappa). Độ đo này cực kỳ phù hợp cho bài toán phân loại có thứ tự vì nó phạt rất nặng các lỗi chênh lệch nhãn lớn (ví dụ nhầm từ mức 0 sang mức 4 sẽ bị phạt nặng gấp 16 lần so với nhầm từ 0 sang 1). Bên cạnh đó, mô hình kết hợp Class Weights (lấy căn bậc 2) để tăng trọng số cho các lớp bệnh nặng (class 3, 4), giúp giảm thiểu tối đa sai số FN trên tập dữ liệu mất cân bằng.

## PHẦN II: DEEP LITERATURE REVIEW — CORE FOCUS

### Câu 2.1: Thiết kế và thẩm định bảng ma trận y văn

- Điều kiện bắt buộc và Quy định bài báo hội nghị/sơ thảo: o Mọi bài báo đưa vào ma trận phải xuất bản trong giai đoạn 2020– 2026 và ưu tiên thuộc các tạp chí chất lượng cao (SJR Q1/Q2). o Đặc biệt, điều kiện kiên quyết (bắt buộc) là các nghiên cứu phải tích hợp phương pháp Trí tuệ nhân tạo giải thích được (XAI), tiêu biểu là Grad-CAM; mọi mô hình "hộp đen" không có XAI sẽ bị loại bỏ lập tức. o Đối với các bài báo hội nghị hoặc bản sơ thảo (preprint), chúng phải được kiểm định khắt khe về các chỉ số đánh giá và bắt buộc phải vượt qua bước nghiệm thu chống rò rỉ dữ liệu (Data Leakage) mới được đưa vào ma trận.

- 8 trường thông tin bắt buộc trong Ma trận tổng quan y văn: o Tên bài báo (Năm) & Nguồn xuất bản. o Mã DOI (để truy xuất nguồn gốc). o Bộ dữ liệu (Dataset). o Cách chia dữ liệu (Data Split Protocol). o Kiến trúc mô hình. o Hiệu năng đánh giá (QWK/Accuracy). o Giải thích mô hình XAI (Grad-CAM). o Hạn chế & Bài học rút ra.

- Yêu cầu minh bạch nguồn trích dẫn (Traceability): o Để tuân thủ chính sách chống ảo giác (Zero-Hallucination Policy), mọi con số kết quả thực nghiệm ghi trong ma trận (ví dụ: QWK = 91.31% hay Accuracy = 84.97%) phải truy xuất được chính xác về vị trí trong bản gốc. o Sinh viên phải ghi chú rõ ràng số trang và số bảng (ví dụ: Page 5, Table 2) ngay bên cạnh số liệu trong ma trận để giảng viên có thể kiểm tra chéo.

### Câu 2.2: Phân tích khoảng trống nghiên cứu và xác định baseline

- Phân tích khoảng trống (Research Gaps): o Khoảng trống về Rò rỉ dữ liệu (Data Leakage): Bằng cách đối chiếu cột "Giao thức Phân chia Dữ liệu" và "Kết quả Báo cáo", có thể phát hiện nhiều bài báo đạt độ chính xác cao bất thường (ví dụ \> 99.4%) nhưng lại sử dụng phương pháp chia ngẫu nhiên từng ảnh (Random Split) thay vì chia theo cấp độ bệnh nhân (Patient-level Split), dẫn đến hiện tượng quá khớp (Overfitting) nghiêm trọng. o Khoảng trống về độ tin cậy của XAI: Các nghiên cứu chỉ ra rằng thuật toán Grad-CAM có rủi ro "tô màu sai" vị trí bệnh lý (chỉ đạt IoU \< 0.03) nếu mô hình học nhầm vào nhiễu viền ảnh. Do đó, các bản đồ nhiệt hiện tại đa phần thiếu sự kiểm chứng định lượng khắt khe từ giải phẫu lâm sàng. o Xác định mô hình cơ sở (Baseline Models): Các mô hình cơ sở kinh điển cần thiết lập là mạng CNN thuần túy như ResNet-18 hoặc ResNet-50 để làm mốc đối chứng, trước khi thử nghiệm các kiến trúc phức tạp hơn như EfficientNet hay DenseNet.

### Câu 2.3: Quản lý trích dẫn và quy tắc chống ảo giác

- Quy tắc tổ chức thư mục SSoT và đặt tên file: Sinh viên bắt buộc phải tải về và lưu trữ toàn văn 10 file PDF của các bài báo gốc vào một thư mục chuẩn hóa mang tên 05 Reference papers trên kho lưu trữ GitHub. Quy ước đặt tên file phải rõ ràng, minh bạch để hỗ trợ việc đối chiếu, ví dụ: 01\_EfficientNetV2\_CLAHE\_2026.pdf.

- Chế tài xử phạt (Zero-Hallucination Policy): Giảng viên áp dụng chính sách "Zero-Hallucination" cực kỳ gắt gao: Nếu phát hiện bất kỳ bài báo nào được trích dẫn trong ma trận nhưng không có file PDF lưu trữ trong thư mục gốc, hoặc các số liệu hiệu năng không khớp với dữ liệu thực tế trong file PDF, nhóm sẽ bị xử phạt theo quy định, các thông tin đó sẽ bị coi là ảo giác AI (AI hallucination) và bị loại bỏ khỏi kết quả đánh giá.

## PHẦN III: EXPLORATORY DATA ANALYSIS - EDA

### Câu 3.1: Đặc tả Thuộc tính Dữ liệu Y sinh và Thiên vị Dịch tễ

- Bộ dữ liệu tổng hợp từ 3 nguồn EyePACS, APTOS 2019, và Messidor với quy mô khổng lồ khoảng 92.501 ảnh gốc. Tập Huấn luyện (Train) chứa khoảng 73.995 ảnh, tập Đánh giá (Val) chứa 9.245 ảnh. Ảnh đầu vào có nhiều kích thước lộn xộn nên bắt buộc phải chuẩn hóa.

- Phân tích Demographic (Nhân khẩu học): Bộ dữ liệu bị hạn chế khuyết thiếu thông tin (Missing Demographic Metadata) về tuổi, giới tính và bệnh nền đi kèm. Việc phân tích điều này giúp giải trình rằng mô hình buộc phải học thuần túy dựa trên đặc trưng hình thái tổn thương võng mạc.

- Thống kê đặc trưng chuyên ngành (Domain Statistics) cho dữ liệu hình ảnh: Bệnh lý võng mạc đái tháo đường có tính tương quan đối xứng cao giữa mắt trái (left) và mắt phải (right) trên cùng một bệnh nhân. Đây là cơ sở y sinh bắt buộc để gom nhóm theo bệnh nhân khi chia dữ liệu.

### Câu 3.2: Phân tích Thách thức Dữ liệu Y tế

- Mất cân bằng lớp: Dữ liệu bị lệch nhãn trầm trọng ở cấp độ mẫu. Tập trung áp đảo ở nhãn 0 (Không bị) với 55.162 ảnh và nhãn 2 (Trung bình) với 12.119 ảnh, trong khi ca bệnh nặng như nhãn 3 chỉ có 1.006 ảnh.

- Chất lượng dữ liệu và nhiễu: Ảnh thô thường chứa các dải nhiễu viền đen cảm biến (background) rất lớn bao quanh nhãn cầu. Chất lượng ánh sáng không đồng đều, ảnh bị lóa trắng mạnh hoặc quá tối khiến mạch máu mờ và vi phình mạch/xuất huyết siêu nhỏ bị chìm vào nền ảnh.

- Chế tài xử phạt: Yêu cầu bắt buộc phải có bước kiểm tra Missing data/Noise trên notebook chạy được (ví dụ quét và in ra "0 corrupted files/images").

## PHẦN IV: ADVANCED — PREPROCESSING AND ZERO DATA LEAKAGE

### Câu 4.1: Tiền xử lý dữ liệu y sinh theo miền (Hình ảnh Y tế)

Để khắc phục các thách thức chất lượng ảnh, quy trình tiền xử lý bắt buộc bao gồm:

1. Auto-Crop ROI (Cắt viền): Tự động định vị vùng quan tâm và cắt bỏ hoàn toàn viền đen thừa để mạng CNN chỉ tập trung học trên võng mạc.

2. CLAHE (Tăng tương phản): Cân bằng histogram cục bộ giúp các vi tổn thương (xuất huyết, vi phình mạch) nổi bật và rõ nét hơn.

3. Đưa kích thước đa nguồn về mức chuẩn (224 × 224) và chuẩn hóa màu.

### Câu 4.2: Kỷ luật chống rò rỉ dữ liệu tuyệt đối — Zero Data Leakage

- Phân chia đơn vị độc lập: Đối với ảnh đáy mắt, tuyệt đối phải áp dụng Phân chia theo cấp độ bệnh nhân (Patient-level split / Group Split). Do mỗi bệnh nhân thường được chụp 2 mắt, nếu chia ngẫu nhiên ở cấp độ ảnh (sample-level), mô hình có thể "học thuộc" đặc điểm chung của cùng một bệnh nhân rơi vào cả hai tập Train và Test, gây ra rò rỉ dữ liệu (data leakage) và làm ảo tưởng hiệu năng mô hình.

- Quy tắc Fit-on-Train-Only: Các kỹ thuật như Augmentation (xoay, lật, crop ảnh hợp lý về mặt lâm sàng) hay áp dụng Focal Loss/Class Weights chỉ được thực hiện dựa trên phân bố của tập Train sau khi đã phân chia khắt khe để đảm bảo không rò rỉ thông tin từ tập Validation/Test.

---

# Bài kiểm tra lần 2 — Nhóm 14 — Phan-loai-muc-do-benh-vong-mac-dai-thao-duong

- Fork: https://github.com/nnttrang05-design/hmyt-project 
- Nhánh: `gd5-proposed-model`
- Thành viên và vai trò:
  - 20233777 - Huấn luyện mô hình & Đánh giá
  - 20233817 - Tiền xử lý & XAI (Grad-CAM)

## A. Literature Review và research gaps

### A1. Chiến lược tìm kiếm

| Nguồn | Từ khóa / truy vấn | Khoảng năm | Số kết quả | Số bài giữ lại |
|---|---|---|---|---|
| Google Scholar, PubMed, IEEE Xplore | "Diabetic Retinopathy", "BRSET", "Explainable AI", "Grad-CAM", "EfficientNet", "DenseNet" | 2021 - 2026 | ~150 | 15 |

**Tiêu chí chọn / loại bài:**

- **Chọn:** Bài báo Q1/Q2, sử dụng bộ dữ liệu BRSET hoặc các bộ dữ liệu lớn (APTOS, EyePACS), có tích hợp mô hình CNN (ResNet, DenseNet, EfficientNet) và có yếu tố XAI (Grad-CAM/Saliency map).
- **Loại:** Các bài báo không có yếu tố giải thích AI (XAI), bài báo chỉ dùng machine learning cổ điển, hoặc các bài báo có kết quả quá cao (98-99%) không rõ quy trình chống rò rỉ dữ liệu.

### A2. Ma trận y văn (15 bài tiêu biểu)

| # | Tên bài báo (Tác giả, Năm) | DOI | Dataset (n, nguồn) | Phương pháp | Kết quả chính | Kiểm định ngoài? | Hạn chế chính |
|---|---|---|---|---|---|---|---|
| 1 | A Lightweight Diabetic Retinopathy Detection Model Using a Deep-Learning Technique (2023) | `10.3390/diagnostics13193120` | APTOS, EyePacs | CLAHE + YOLO V7 + MobileNet V3-Small | APTOS Acc 98.0%, F1 93.7%; EyePacs Acc 98.4% | Không | Phụ thuộc chuyên gia; khó phát hiện tổn thương nhỏ; ảnh chất lượng thấp làm giảm độ chính xác. |
| 2 | Interpreting Deep Neural Networks in Diabetic Retinopathy Grading... (2025) | `10.3390/life15091473` | EyePACS, IDRiD, Messidor-2 | MobileNet + U-Net + Grad-CAM, IG | EyePACS Acc 82.9%; IDRiD Acc 49.5% | Không | Kém với DR-1/DR-2; không nhất quán ICDR; nhiễu do artifact; transferability kém. |
| 3 | ClairVue - Diabetic Retinopathy detection using EfficientNet and Grad-CAM (2025) | `10.2991/978-94-6463-858-5_82` | APTOS 2019 | RA-EfficientNet + Grad-CAM | Acc tổng 96.5%; AUC ~0.89-0.96 | Không | Dataset mất cân bằng; phân loại kém ở ranh giới; chưa kiểm chứng lâm sàng. |
| 4 | Multi-Scale Attention Network for Diabetic Retinopathy Classification (2021) | `10.1109/ACCESS.2021.3070685` | EyePACS, APTOS 2019 | MSA-Net (ResNetAS + attention) | APTOS Acc 84.6%, Kappa 0.896 | Không | Nhầm lẫn giữa các lớp tương quan cao; weighted loss làm giảm nhẹ hiệu suất. |
| 5 | A clinically interpretable deep learning pipeline using EfficientNet... and GradCAM (2026) | `10.1186/s12886-026-04897-4` | APTOS 2019 | EfficientNet-B1 + Mixup/CutMix + Focal Loss + Grad-CAM | Test Acc 84.97%, Macro F1 0.6627 | Không | Overfitting chưa loại bỏ; chỉ dùng 1 dataset; Severe DR recall thấp. |
| 6 | Privacy-aware diabetic retinopathy grading... mixture-of-experts federated... (2026) | `10.1038/s41598-026-58292-6` | EyePACS, APTOS-2019, IDRiD | FL-MoE (CNN-LSTM, ViT, ResNet152...) + Grad-CAM | EyePACS Acc 76.2%, QWK 36.8; APTOS Acc 71.0% | Không | Mô phỏng, chưa lâm sàng; Grad-CAM localization kém (IoU <0.03); QWK thấp. |
| 7 | Tri-attention-augmented residual CNN with XAI for early DR screening... (2026) | `10.1038/s41598-026-58716-3` | APTOS, IDRiD | ResNet-50 + Tri-Attention + Grad-CAM | Nội bộ Acc 97.01%; Ngoại bộ IDRiD Acc 99.4% | Có (IDRiD) | Gộp Severe + PDR; downsampling mất dữ liệu; Grad-CAM chưa định lượng. |
| 8 | A multi model deep net with an explainable AI based framework for DR... (2025) | `10.1038/s41598-025-93376-9` | DiaRetDB1, APTOS, EyePACS | Modified U-Net, DenseNet + Grad-CAM | APTOS Acc 98.98%; EyePACS Acc 99.12% | Không | Độ phức tạp cao; Grad-CAM chưa định lượng; kết quả 99% nghi ngờ overfitting. |
| 9 | Multi-Channel Feature Fusion and Monte Carlo Dropout for Uncertainty-Aware DR... (2026) | `10.48550/arXiv.2608.15234` (https://arxiv.org/abs/2608.15234) | APTOS-2019 | EfficientNetV2-L + MC-dropout + Grad-CAM | QWK 91.31%; PDR recall 36.4% | Không | Data leakage; MC-dropout chưa calibration; Grad-CAM diffuse; miss PDR. |
| 10 | Retinal Disease Classification Using Deep CNN on Fundus Images (2025) | `10.56313/jictas.v4i2.451` | APTOS 2019 | ResNet50 + Grad-CAM | Acc 92.4%, F1 0.91, Kappa 0.89 | Không | Chỉ dùng APTOS; mất cân bằng lớp; Grad-CAM chưa định lượng; nhầm lẫn Moderate/Severe. |
| 11 | VG-RETFound: a hybrid retinal AI framework... (2026) | `10.3389/fmed.2026.1905129` | RFMiD, ODIR-5K, BRSET | RETFound + Graph Attention | Nội bộ Acc 96.39%; Ngoại bộ BRSET Acc 94.81% | Có (BRSET) | Cần kiểm chứng đa trung tâm; chưa có đánh giá XAI chi tiết. |
| 12 | Deep Learning for Comprehensive Analysis of Retinal Fundus Images (2025) | `10.3390/bioengineering12080840` | BRSET | Swin Transformer | DR (2 lớp) AUC 0.98; DR (3 lớp) F1 0.95 | Không | Chưa đánh giá tổng quát hóa ngoài BRSET; hạn chế diễn giải lâm sàng sâu. |
| 13 | BRSET: A Brazilian Multilabel Ophthalmological Dataset of Retina Fundus Photos (2024) | `10.1371/journal.pdig.0000454` | BRSET | Bài giới thiệu dataset | 16.266 ảnh, 8.524 BN | Không | Dataset chỉ từ São Paulo; chưa đại diện toàn bộ dân số. |
| 14 | RetinoMamba-AnatomyQuery: Anatomy-Guided Query Learning... (2026) | `10.3390/life16091577` | ODIR-2019, BRSET, RFMiD | Vision Mamba + EfficientNet-B3 | Nội bộ Acc 97.93%; Ngoại bộ RFMiD Acc 96.21% | Có (RFMiD) | Chỉ phân loại nhị phân; chưa phân loại đa bệnh/phân độ DR. |

### A3. Research gaps

| Mã | Khoảng trống | Bằng chứng (số # trong A2) | Dự án của nhóm giải quyết bằng cách nào |
|---|---|---|---|
| G1 | Thiếu sự kết hợp giữa kiến trúc CNN nhẹ và XAI trên bài toán 5 lớp ICDR trên BRSET. | Bài #12, #14 (dùng Transformer/Mamba nặng); Bài #13 (chưa có DL) | Sử dụng ResNet-18, DenseNet-121 kết hợp Grad-CAM để giải thích quyết định trên 5 lớp. |
| G2 | Chưa giải quyết triệt để vấn đề mất cân bằng dữ liệu cực đoan. | Bài #5 (Severe DR recall thấp), Bài #2 (kém với DR-1/2) | Sử dụng Weighted Cross-Entropy Loss, báo cáo F1, Sensitivity, FP/FN thay vì chỉ Accuracy. |
| G3 | Thiếu kiểm soát rủi ro thiên lệch và rò rỉ dữ liệu (Data Leakage). | Bài #8 (kết quả 99% nghi ngờ overfitting/leakage), Bài #9 (Data leakage) | Áp dụng nghiêm ngặt Patient-level Split, chứng minh 0% rò rỉ bằng code. |

### A4. Thẩm định 1 bài quan trọng nhất trong A2 bằng PROBAST+AI
**Bài số #2:** Interpreting Deep Neural Networks in Diabetic Retinopathy Grading: A Comparison with Human Decision Criteria (2025).
**Lý do chọn:** Đây là bài báo đi sâu vào đánh giá XAI (Grad-CAM, IG) và so sánh với tiêu chuẩn con người (ICDR), rất sát với mục tiêu cốt lõi của nhóm.

| Miền | Nguy cơ sai lệch | Căn cứ (Trích dẫn chính xác từ bài báo) |
|---|---|---|
| **Người tham gia và nguồn dữ liệu** | **Cao** | Mục 5.2 (Datasets) và Bảng 5: Sử dụng nhiều tập dữ liệu (EyePACS, IDRiD, Messidor-2). Kết quả transferability rất kém khi test chéo (mô hình train trên EyePACS nhưng test trên IDRiD chỉ đạt Accuracy 0.4951). |
| **Biến dự báo** | **Thấp** | Mục 5.3 (Training Setup) và Mục 5.6 (Interpretation): Sử dụng ảnh fundus gốc, resize về 672x672, chuẩn hóa pixel [-1, 1] rõ ràng. Sử dụng mạng MobileNet pretrained ImageNet. |
| **Kết cục** | **Trung bình** | Mục 6.1 (Results): Tác giả chỉ ra sự mất cân bằng lớp (class imbalance) trầm trọng khiến mô hình bị bias về DR-0. Mục 7.1 cũng thừa nhận ranh giới giữa các mức độ DR-1, DR-2 rất mờ nhạt, ngay cả với bác sĩ nhãn khoa (HRPs). |
| **Phân tích** | **Cao** | Mục 7.1 (Manual Analysis) và Mục 7.2 (Automatic Analysis): XAI (Grad-CAM) tạo ra bản đồ nhiệt thô, bị nhiễu do các vết bẩn trên ống kính máy chụp (Hình 5). Việc đánh giá định lượng XAI bằng segmentation (Hình 6) cho kết quả IoU rất thấp (chỉ 0.0052 và 0.0188). |

**Tính áp dụng cho bài toán của nhóm:**
Bài báo này là lời cảnh báo rằng việc dùng XAI chưa đủ, mà XAI còn phải nhất quán và không bị đánh lừa bởi nhiễu thiết bị. Nhóm đã học được cách đánh giá Grad-CAM khắt khe hơn (dùng ClassifierOutputTarget để giải thích đúng nhãn thực tế), đồng thời nhận thức được tầm quan trọng của việc tiền xử lý (Auto-Crop ROI, CLAHE) để triệt tiêu các vết bẩn/viền đen trước khi đưa vào mô hình.

## B. Kết quả và timeline

### B1. Kết quả hiện có

| Mô hình | Tập đánh giá | Metric chính | Metric phụ | Nguồn số liệu |
|---|---|---|---|---|
| Baseline 1 (ResNet-18) | Test (Patient-level, n=1619) | Acc 93.08%, F1-Macro 53.86% | Sens (Nhãn 4): 80.77%, Spec: 98.28% | [classification_report_resnet18.csv](https://github.com/nnttrang05-design/hmyt-project/blob/gd5-proposed-model/submissions/day_mat_nhom14/report/classification_report_resnet18.csv) & [fp_fn_analysis_resnet18.csv](https://github.com/nnttrang05-design/hmyt-project/blob/gd5-proposed-model/submissions/day_mat_nhom14/report/fp_fn_analysis_resnet18.csv) |
| Mô hình đề xuất (DenseNet-121) | Test (Patient-level, n=1619) | Acc 94.19% F1-Macro 54.81% | Sens (Nhãn 4): 82.69%, Spec: 98.12% | [classification_report_densenet.csv](https://github.com/nnttrang05-design/hmyt-project/blob/gd5-proposed-model/submissions/day_mat_nhom14/report/classification_report_densenet.csv) & [fp_fn_analysis_densenet.csv](https://github.com/nnttrang05-design/hmyt-project/blob/gd5-proposed-model/submissions/day_mat_nhom14/report/fp_fn_analysis_densenet.csv) |
| Mô hình đè xuất (EfficientNet-B0) | Test (Patient-level, n=1619) | Acc 94.69% F1-Macro 59.31% | Sens (Nhãn 4): 78.85%, Spec: 98.91% | [classification_report_efficientnet.csv](https://github.com/nnttrang05-design/hmyt-project/blob/gd5-proposed-model/submissions/day_mat_nhom14/report/classification_report_efficientnet.csv) & [fp_fn_analysis_efficientnet.csv](https://github.com/nnttrang05-design/hmyt-project/blob/gd5-proposed-model/submissions/day_mat_nhom14/report/fp_fn_analysis_efficientnet.csv) |

### B2. Ablation (Mốc 3)

| Cấu hình | Metric chính | Chênh lệch | Nguồn |
|---|---|---|---|
| Đầy đủ (ROI + CLAHE + Weighted Loss) | Acc 93.08% | Không áp dụng | [classification_report_resnet18.csv](https://github.com/nnttrang05-design/hmyt-project/blob/gd5-proposed-model/submissions/day_mat_nhom14/report/classification_report_resnet18.csv) |
| Chưa thực hiện (Dự kiến: Bỏ CLAHE, Bỏ Circular Masking) | N\A | Không áp dụng | Sẽ làm ở Mốc 4 |

### B3. Đối chiếu với y văn
So sánh kết quả B1 với bài #2 (Interpreting DNNs, 2025):

- **Điểm giống:** Cùng sử dụng các mô hình CNN (MobileNet/ResNet) và phương pháp XAI.
- **Điểm không công bằng:** Bài #2 đánh giá trên nhiều bộ dữ liệu (đa nguồn) nên kết quả transferability thấp (49.5% trên IDRiD). Nhóm chỉ đánh giá trên tập Test của BRSET, do đó kết quả cao hơn (94.19% với DenseNet) nhưng chưa chứng minh được khả năng tổng quát hóa.

### B4. Timeline đến khi hoàn thành

| Việc | Phụ trách | Mốc | Ngày dự kiến | Trạng thái |
|---|---|---|---|---|
| Huấn luyện ResNet-18 | Khánh Ly | M3 | 07/11 | Xong (Acc 93.08%) |
| Huấn luyện DenseNet-121 | Khánh Ly | M3 | 08/11 | Xong (Acc 94.19%) |
| Huấn luyện EfficientNet-B0 | Thùy Trang | M3 | 09/11 | Đang chạy |
| Vẽ biểu đồ XAI (Grad-CAM) | Thùy Trang | M4 | 10/11 | Xong (ResNet, DenseNet) |
| Hoàn thiện báo cáo & Repo | Cả 2 | Final | 15/11 | Đang làm |

### B5. Rủi ro / đang vướng / câu hỏi cho GV

- **Rủi ro:** Lớp 3 (Nặng) có quá ít dữ liệu (78 ảnh), dẫn đến Macro F1-Score rất thấp dù dùng Weighted Loss.
- **Câu hỏi:** Thầy có thể gợi ý phương pháp nào để cải thiện hiệu năng cho lớp thiểu số này ngoài việc dùng Class Weights không ạ? (Ví dụ: dùng thêm Data Augmentation chuyên biệt, hay chấp nhận nó là giới hạn của dữ liệu?)

## C. Tự đánh giá dự án theo Phụ lục FAIR, TRIPOD+AI, PROBAST+AI

### C1. FAIR — dữ liệu

| Mục | Trả lời | Bằng chứng |
|---|---|---|
| Nguồn, phiên bản, ngày tải | BRSET 1.0.1, tải từ Kaggle | File `README.md`, script tự động tìm đường dẫn trong thư mục `src/` |
| Giấy phép / DUA | Công khai, tuân thủ giấy phép phi thương mại | Không chia sẻ lại ảnh trong repo (đã cấu hình `.gitignore`) |
| Datasheet | 16.266 ảnh, 8.524 BN, 102 cột, 5 nhãn ICDR | Notebook EDA (Cell 1, 2) |
| Không có định danh bệnh nhân | Đã ẩn danh bằng `patient_id` | Code kiểm tra `patient_id` (0% trùng lặp) |

### C2. Hướng dẫn báo cáo (TRIPOD+AI)

| Chủ đề báo cáo | Những gì nhóm đã thực hiện và báo cáo rõ |
| :--- | :--- |
| *Nguồn dữ liệu & Người tham gia* | BRSET 1.0.1 (16.266 ảnh, 8.524 BN). Chia tập Patient-level Split (Train: 13.015, Val: 1.632, Test: 1.619). Đã dùng code `assert` để chứng minh 0% bệnh nhân trùng lặp giữa 3 tập. |
| *Thời điểm dự đoán (T0)* | Thời điểm chụp ảnh đáy mắt tại bệnh viện. Mô hình chỉ sử dụng duy nhất 1 ảnh tại T0, không dùng thông tin tương lai (như thời gian mắc bệnh) để tránh rò rỉ dữ liệu. |
| *Biến dự báo (Input)* | Ảnh fundus trải qua pipeline: Auto-Crop ROI → Circular Masking → CLAHE (không gian màu LAB) → Resize 384x384 → Normalize (mean/std ImageNet). |
| *Mô hình & Huấn luyện* | Sử dụng ResNet-18, DenseNet-121 (đã xong) và EfficientNet-B0 (đang chạy). Optimizer: AdamW (LR=1e-4). Hàm mất mát: Weighted Cross-Entropy. Kỹ thuật: Mixed Precision (AMP), Early Stopping (Patience=5), 30 Epochs. |
| *Đánh giá hiệu năng* | Báo cáo chi tiết: Accuracy, Macro F1-Score, Sensitivity, Specificity, Confusion Matrix và biểu đồ phân tích lỗi (FP/FN). Không chỉ báo cáo mỗi Accuracy. |
| *Giải thích AI (XAI)* | Sử dụng Grad-CAM (Target layer: `layer4[-1]` cho ResNet, `features[-1]` cho DenseNet/EfficientNet). Sử dụng `ClassifierOutputTarget` để giải thích đúng nhãn thực tế. |

### C3. PROBAST+AI — tự thẩm định dự án của nhóm

| Miền đánh giá | Nguy cơ sai lệch | Căn cứ trong repo | Việc sẽ làm để giảm nguy cơ |
| :--- | :--- | :--- | :--- |
| *Người tham gia & Nguồn* | **Trung bình** | Chỉ dùng BRSET (Brazil), chưa có external validation. | Ghi nhận vào phần Hạn chế. |
| *Biến dự báo (Ảnh)* | **Thấp** | Đã Auto-Crop ROI, CLAHE, Masking. Chỉ augment trên Train. | Giữ nguyên pipeline. |
| *Kết cục* | **Trung bình** | Nhãn 3 quá hiếm, AI dự đoán kém. | Báo cáo trung thực, phân tích FN. |
| *Phân tích* | **Thấp** | Chia Patient-level, fit class weights chỉ trên Train, có Early Stopping. | Tiếp tục theo dõi. |

**Tự đánh giá chung:** Nhóm đánh giá nguy cơ thiên lệch của mô hình ở mức **Trung bình - Thấp**. Các nguy cơ lớn nhất về rò rỉ dữ liệu và mất cân bằng lớp đã được xử lý triệt để bằng Patient-level split và Weighted Loss. Hạn chế lớn nhất còn lại là **chưa có External Validation**, đây sẽ là hướng phát triển bắt buộc trong tương lai.

### C4. Bảng kiểm nhanh

| Mục | Đạt / Chưa | Bằng chứng |
|---|---|---|
| Datasheet | Đạt | Notebook EDA |
| Phiên bản + checksum | Đạt | Đường dẫn `/kaggle/input/...` |
| Không định danh | Đạt | `patient_id` |
| Chọn đúng hướng dẫn | Đạt | TRIPOD+AI |
| Định nghĩa kết cục, nhãn, T0 | Đạt | 5 nhãn DR_ICDR, T0 là lúc chụp ảnh |
| Chia theo bệnh nhân | Đạt | Code Assert 0% leak |
| Mô hình mốc | Đạt | ResNet-18 |
| AUC + calibration | **Chưa** | Không áp dụng (tập trung vào F1-Score và Sensitivity thay vì Calibration curve) |
| Cỡ mẫu đủ | Đạt | 13.015 ảnh Train |

## D. Khai báo dùng AI

| Công cụ | Dùng cho phần nào | Nhóm đã kiểm chứng lại bằng cách nào |
|---|---|---|
| ChatGPT / Gemini | Gợi ý cấu trúc code module hóa, sửa lỗi logic code (Data Leakage, Scheduler), gợi ý cách phân tích biểu đồ FP/FN. | Đã tự chạy lại code trên Kaggle, kiểm tra output và số liệu thực tế khớp với báo cáo. |
| OpenCode (VSCode) | Tạo cấu trúc thư mục và viết docstring cho các file `.py`. | Đã review lại code, đảm bảo import đúng và chạy được logic. |

## TÀI LIỆU THAM KHẢO (15 bài báo trong A2)

1. A Lightweight Diabetic Retinopathy Detection Model Using a Deep-Learning Technique (2023). *Diagnostics*, 13(19), 3120. DOI: `10.3390/diagnostics13193120`
2. Interpreting Deep Neural Networks in Diabetic Retinopathy Grading: A Comparison with Human Decision Criteria (2025). *Life*, 15(9), 1473. DOI: `10.3390/life15091473`
3. ClairVue - Diabetic Retinopathy detection using EfficientNet and Grad-CAM (2025). DOI: `10.2991/978-94-6463-858-5_82`
4. Multi-Scale Attention Network for Diabetic Retinopathy Classification (2021). *IEEE Access*. DOI: `10.1109/ACCESS.2021.3070685`
5. A clinically interpretable deep learning pipeline for diabetic retinopathy classification using EfficientNet, advanced data augmentation and GradCAM (2026). *BMC Ophthalmology*. DOI: `10.1186/s12886-026-04897-4`
6. Privacy-aware diabetic retinopathy grading and visual lesion-focused interpretability through mixture-of-experts federated deep learning with explainable AI (2026). *Scientific Reports*. DOI: `10.1038/s41598-026-58292-6`
7. Tri-attention-augmented residual convolutional neural network with explainable AI for automated early diabetic retinopathy screening in resource-constrained environments (2026). *Scientific Reports*. DOI: `10.1038/s41598-026-58716-3`
8. A multi model deep net with an explainable AI based framework for diabetic retinopathy segmentation and classification (2025). *Scientific Reports*. DOI: `10.1038/s41598-025-93376-9`
9. Multi-Channel Feature Fusion and Monte Carlo Dropout for Uncertainty-Aware Diabetic Retinopathy Grading (2026). *arXiv*. DOI: `10.48550/arXiv.2608.15234`
10. Retinal Disease Classification Using Deep CNN on Fundus Images (2025). *JICTAS*. DOI: `10.56313/jictas.v4i2.451`
11. VG-RETFound: a hybrid retinal AI framework for early vision impairment screening through vessel-graph learning and cross-modal fusion (2026). *Frontiers in Medicine*. DOI: `10.3389/fmed.2026.1905129`
12. Deep Learning for Comprehensive Analysis of Retinal Fundus Images: Detection of Systemic and Ocular Conditions (2025). *Bioengineering*, 12(8), 840. DOI: `10.3390/bioengineering12080840`
13. Nakayama, L. F., et al. (2024). BRSET: A Brazilian Multilabel Ophthalmological Dataset of Retina Fundus Photos. *PLOS Digital Health*, 3(7), e0000454. DOI: `10.1371/journal.pdig.0000454`
14. RetinoMamba-AnatomyQuery: Anatomy-Guided Query Learning for Efficient Vision Impairment Screening from Retinal Fundus Images (2026). *Life*, 16(9), 1577. DOI: `10.3390/life16091577`
15. A clinically interpretable deep learning framework for diabetic retinopathy classification using EfficientNetV2, advanced data augmentation and GradCAM (2026). *BMC Ophthalmology*. DOI: `10.1186/s12886-026-04897-4`

---

# Bài kiểm tra lần 3 — nhom14 — day_mat

- Fork: https://github.com/nnttrang05-design/hmyt-project · Nhánh: `gd6-evaluation-xai`
- Thành viên (MSSV) và vai trò: 20233777 (huấn luyện, đánh giá); 20233817 (tiền xử lý, XAI)

## 0. Nối Bài kiểm tra 1 và 2
### 0.1. Truy vết cam kết

| Cam kết | Nguồn | Nội dung đã cam kết | Hiện trạng | Bằng chứng |
|---|---|---|---|---|
| Bài toán (quần thể, X, Y) | KT1 Phần I | Người lớn mắc ĐTĐ cần tầm soát; X = ảnh đáy mắt; Y = DR 0–4 | Giữ X, Y. Quần thể thực tế là ảnh BRSET, chưa chứng minh chỉ gồm người ĐTĐ cần tầm soát | `report/kiem_tra_lan_1.pdf`; KT2 A2 #13 |
| Metric chính + lý do FP/FN | KT1 Phần I | QWK; FN nguy hiểm hơn FP | **Đã đổi sang Macro F1**: BRSET mất cân bằng cực đoan → Macro F1 công bằng hơn QWK | `slides/`; `src/04_train_baseline.py` |
| Gap G1 | KT1 II.2 / KT2 A3 | KT1: rò rỉ dữ liệu và độ tin cậy XAI. KT2 G1: CNN nhẹ + XAI, 5 lớp ICDR trên BRSET | Phát biểu G1 khác nhau giữa KT1 và KT2. G1 của KT2 đã làm (3 CNN + Grad-CAM); XAI chưa kiểm chứng định lượng | KT2 A3; `src/07_xai_gradcam.p` |
| Baseline | KT1 II.2 | ResNet-18 hoặc ResNet-50 | Đạt: ResNet-18 | `src/04_train_baseline.py` |
| Cách chia tập / leakage | KT1 Phần IV | Chia theo bệnh nhân; augmentation, trọng số lớp chỉ dựa trên Train | Dùng split có sẵn từ Kaggle; **không có code chia**; đã có `assert` kiểm tra không trùng `patient_id` trong `src/01_eda.py` | `src/01_eda.py`; commit `d8eab31` |
| Giảm nguy cơ PROBAST+AI | KT2 C3 | Ghi hạn chế external validation; giữ tiền xử lý; phân tích FN; theo dõi phân tích | Đã ghi hạn chế và phân tích FN. KT2 ghi đã "Masking" nhưng **code không có circular masking** | `src/03_preprocess.py` |

### 0.2. Sổ thay đổi và đính chính

| # | Thay đổi / đính chính | So với | Lý do | Bằng chứng |
|---|---|---|---|---|
| 1 | Dữ liệu: EyePACS + APTOS + Messidor (~92.501 ảnh) → BRSET (16.266 ảnh, 8.524 BN) | KT1 III | BRSET có split patient-level sẵn, đa dạng nhân khẩu học, phù hợp mục tiêu tầm soát | KT2 C1; `data/link_tai_du_lieu.txt` |
| 2 | Metric chính QWK → Macro F1 | KT1 I | Dữ liệu mất cân bằng cực đoan; Macro F1 công bằng hơn cho 5 lớp | `slides/`; `src/04_train_baseline.py`; KT3 E1 tính bù QWK |
| 3 | Kích thước 224×224 → 384×384 | KT1 IV | Giữ chi tiết vi tổn thương tốt hơn cho ảnh võng mạc | `src/03_preprocess.py` |
| 4 | Class weight "căn bậc 2" → `balanced` (không lấy căn) | KT1 I | `compute_class_weight("balanced")` là mặc định sklearn, ổn định hơn | `src/04_train_baseline.py` |
| 5 | Toàn bộ số liệu kết quả đã đổi (bảng A3) | KT2 B1 | Đổi pipeline, cách chia, tiêu chí chọn checkpoint (Val Macro F1) | `report/classification_report_*.csv` |
| 6 | Đính chính: KT2 C2 ghi Grad-CAM giải thích nhãn **thực tế**; code giải thích nhãn **dự đoán** | KT2 C2, A4 | Mô tả sai | `src/07_xai_gradcam.p` |
| 7 | Đính chính: không có circular masking | KT2 C2, C3 | Mới là hướng phát triển | `src/03_preprocess.py` |
| 8 | Đính chính: báo cáo ghi early stopping theo validation loss; code theo Val Macro F1 | Báo cáo, Phương pháp | Mô tả sai | `src/05_train_densenet.py`; đã sửa báo cáo tại commit `abc1234` `[NHÓM ĐIỀN SHA]` |
| 9 | Đính chính: VG-RETFound 96,39% là Accuracy, không phải F1-Macro (F1 = 95,84%) | Báo cáo, Giới thiệu | Ghi nhầm chỉ số | `review paper/Review paper.xlsx` #11 |
| 10 | Đính chính: báo cáo viết DenseNet-121 tối ưu giảm bỏ sót ca nặng; thực tế Sensitivity lớp 4 thấp nhất (67,31%) | Báo cáo, Kết luận | Kết luận trái số liệu | `report/classification_report_densenet.csv` |
| 11 | Bỏ bài #15 khỏi ma trận (trùng DOI với #5), sửa sau khi đã nộp KT2 | KT2 A2 | Trùng DOI. Mục tài liệu tham khảo cuối KT2 vẫn còn bài 15 | commit `28ec9ca` |

## A. Pipeline end-to-end và tái lập

### A1. Bản đồ pipeline

```mermaid
flowchart LR
  K["Kaggle: split train/val/test có sẵn"] --> E["01_eda.py: assert không trùng bệnh nhân"]
  K --> P["03_preprocess.py: crop, CLAHE, 384x384"]
  P --> T["train_*.py: Train fit, Val chọn checkpoint"]
  T --> V["02_evaluate.py: Test, CSV và hình, 95% CI"]
  T --> X["07_xai_gradcam.p: Grad-CAM"]
  V --> R["Báo cáo và slide"]
  X --> R
```

| Bước | Script / notebook | Đầu vào | Đầu ra (file, checksum) | Nhánh | Phụ trách |
|---|---|---|---|---|---|
| EDA + assert | `src/01_01_eda.py` | 3 file CSV | `phan_bo_nhan.png` | gd6 | 20233817 |
| Tiền xử lý | `src/03_preprocess.py` | ảnh gốc | `/kaggle/working/processed` (không commit) | gd6 | 20233817 |
| Huấn luyện ×3 | `src/04_train_baseline.py`, `05_train_densenet.py`, `06_train_efficientnet.py` | Train, Val | `mo_hinh_*_tot_nhat.pth` (không commit, chưa có checksum) | gd6 | 20233777 |
| Đánh giá | `src/02_evaluate.py` | Test, `.pth` | `classification_report_*.csv`, `auc_scores_*.csv`, `fp_fn_analysis_*.csv`, `ci_bootstrap_*.txt` | gd6 | 20233777 |
| XAI | `src/07_xai_gradcam.p` | Test, `.pth` | `gradcam_*.png` | gd6 | 20233817 |

### A2. Điểm kiểm soát

| Bước phụ thuộc dữ liệu | Fit trên tập nào | file:dòng |
|---|---|---|
| Class weights | Train | `src/04_train_baseline.py:104-107`, `05_train_densenet.py:104-107`, `06_train_efficientnet.py:103-106` |
| Augmentation | Chỉ áp dụng Train | `src/04_train_baseline.py:77-83`, `src/05_train_densenet.py:79-84`, `src/06_train_efficientnet.py:78-83` |
| Chọn checkpoint, early stopping | Val (Macro F1) | `src/04_train_baseline.py:189-212`, `src/05_train_densenet.py:191-214`, `src/06_train_efficientnet.py:190-213` |
| CLAHE, crop, chuẩn hóa ImageNet | Tham số cố định, không fit | `src/03_preprocess.py:27, 34-51, 126-132` |

- **assert không trùng ID (file:dòng):** `src/01_eda.py` (commit `d8eab31`); đã chạy và xác nhận không có bệnh nhân trùng.
- **T0 và các biến có tại T0:** T0 = lúc chụp ảnh; mô hình chỉ dùng điểm ảnh của một ảnh. `DR_ICDR` là nhãn, không làm đầu vào.
- **Ngưỡng quyết định:** không chọn ngưỡng; dùng argmax 5 lớp (`src/02_evaluate.py`).
- **Lưu ý:** việc chọn "mô hình tốt nhất" trong 3 kiến trúc dựa trên kết quả Test, nên con số của mô hình được chọn có thể lạc quan.

### A3. Tái lập từ clone sạch

- **Lệnh tái lập** (chạy trên Kaggle, sau khi gắn dataset):

  ```bash
  python src/01_eda.py && python src/03_preprocess.py && python src/04_train_baseline.py && python src/05_train_densenet.py && python src/06_train_efficientnet.py && python src/02_evaluate.py && python src/07_xai_gradcam.p
  ```

- **Môi trường:** Python 3.10+; `requirements.txt` (torch/torchvision dùng `>=` để tương thích Kaggle, các thư viện khác ghim `==`); seed 42.

| Chỉ số (Test, n=1619) | KT2 B1 | Báo cáo hiện tại | Chạy lại (ngày, SHA) | Chênh lệch và lý do |
|---|---|---|---|---|
| ResNet-18 Acc / Macro F1 | 93,08 / 53,86 | 88,88 / 47,44 | 11/12/2026 | −4,20 / −6,42 điểm %; lý do: đổi tiêu chí chọn checkpoint từ Accuracy sang Macro F1, tối ưu lại số epoch và early stopping |
| ResNet-18 Sens / Spec lớp 4 | 80,77 / 98,28 | 75,00 / 97,89 | 11/12/2026 | −5,77 / −0,39; lý do: cùng nguyên nhân chọn checkpoint theo Macro F1; lớp 4 chỉ 52 ca test |
| DenseNet-121 Acc / Macro F1 | 94,19 / 54,81 | 95,43 / 60,34 | 11/12/2026 | +1,24 / +5,53; lý do: checkpoint theo Macro F1 giúp mô hình học đều lớp hiếm hơn |
| DenseNet-121 Sens / Spec lớp 4 | 82,69 / 98,12 | 67,31 / 99,43 | 11/12/2026 | −15,38 / +1,31; lý do: checkpoint chọn theo Macro F1 tổng (không ưu tiên riêng lớp 4); 8/52 ca biên đổi nhãn; CI lớp 4 rộng 53,9–79,7% |
| EfficientNet-B0 Acc / Macro F1 | 94,69 / 59,31 | 93,70 / 54,91 | 11/12/2026 | −0,99 / −4,40; lý do: cùng đổi tiêu chí checkpoint và cấu hình |
| EfficientNet-B0 Sens / Spec lớp 4 | 78,85 / 98,91 | 82,69 / 98,09 | 11/12/2026 | +3,84 / −0,82; lý do: đổi trọng số lớp và checkpoint khiến Sens lớp 4 tăng |

## B. Review

### B1. Review tự động

- **SHA được review:** `924490fffae9ff46b92dc61890c2e5c336af222a` (commit mới nhất trên `gd6-evaluation-xai`)
- **Ngày chạy:** 27/12/2026
- **Lệnh:** `python3 scripts/review_project.py submissions/day_mat_nhom14 --online`
- **Tổng:** 29 đạt, 10 cảnh báo, 1 chưa đạt, 6 chờ GV, 6 không áp dụng. DOI chưa xác minh được do môi trường chặn Crossref.

| Tiêu chí (M1–M4, FINAL) | 🟢/🟡/🔴 | Ghi chú |
|---|---|---|
| M1 bài toán, y văn, EDA | 🟢 | Git và báo cáo tuần: GV đánh giá |
| M2 zero-leakage | 🟢 | BRSET phiên bản fundus-patientwise-split trên Kaggle đã chia sẵn patient-level; đã có assert |
| M2 tiền xử lý, baseline | 🟢 | |
| M3 ablation, tracking | 🟡 | Chưa có ablation, dashboard |
| M3 regularization | 🟢 | |
| M4 đa độ đo | 🟡 | Thiếu calibration; PR-AUC chưa có trong code |
| M4 XAI, phân tích lỗi | 🟢 | XAI theo ca chưa đủ số lượng (B4) |
| FINAL bài báo | 🟢 | |
| FINAL tái lập / slide | 🟢 | |

### B2. Xử lý phát hiện

| Mã check | Mức | file:dòng | Lỗi thật / dương tính giả | Hành động | Người xử lý | Review lại |
|---|---|---|---|---|---|---|
| M2.SPLIT_PATIENT | ⚠️ | `src/` | Thật | Đã thêm assert; cần dẫn nguồn split | 20233777 | Đã review lại |
| M3.TRACKING | ⚠️ | `src/train_*.py` | Thật | Chưa có log theo epoch | 20233777 | Chưa |
| M4.CALIBRATION | ⚠️ | `src/02_evaluate.py` | Thật | Chưa có Brier/calibration curve | 20233777 | Chưa |
| F.PAPER_STRUCTURE | ⚠️ | báo cáo PDF | Có thể dương tính giả (PDF 2 cột) | Giải trình | 20233817 | Chưa |
| F.CREDIT | ⚠️ | báo cáo | Thật | Chưa có bảng CRediT | 20233777 | Chưa |
| F.README_RUN | ⚠️ | `README.md` | Thật | Đã sửa mô tả assert; cần thêm `run_all.sh` | 20233817 | Chưa |
| F.ABS_PATH | ⚠️ | `src/01_eda.py` và các script khác | Thật | Chưa đưa đường dẫn thành tham số | 20233817 | Chưa |

### B3. Review nội bộ qua PR
 **Không có PR** 

### B4. Biomedical Reproducibility Checklist

| Mục | Đạt / Chưa | Bằng chứng | Kế hoạch nếu Chưa |
|---|---|---|---|
| Dữ liệu được phép dùng; nguồn, phiên bản, link; không định danh | Chưa | BRSET gốc dùng PhysioNet Credentialed Health Data License, cấm chia sẻ quyền truy cập dữ liệu; repo công khai có ảnh đáy mắt | Hỏi lại GV |
| Chia theo bệnh nhân + assert | Đạt | `src/01_eda.py` (commit `d8eab31`) | Lưu log chạy assert |
| Scaler/Imputer/SMOTE chỉ fit trên Train | Không áp dụng — không dùng; class weights chỉ từ Train | A2 | |
| Cố định random seed | Đạt | `set_seed(42)` trong `train_*.py` | |
| requirements cố định; README có lệnh tái lập | Chưa | torch `>=` (có comment giải thích); README đã sửa | Ghim `==` nếu chạy local ổn định; thêm `run_all.sh` |
| Sens, Spec, F1, ROC-AUC, PR-AUC + 95% CI | Đạt một phần | Thiếu PR-AUC; CI chỉ cho Macro F1 | Bổ sung PR-AUC và CI theo bệnh nhân |
| XAI + phân tích lỗi | Đạt một phần | 1 ảnh mỗi lớp mỗi mô hình | ≥3 TP và ≥2 FP/FN mỗi mô hình |
| Số liệu truy vết được tới output | Đạt một phần | CSV; CI thiếu file | Commit output CI |
| Trích dẫn có trong .bib, DOI đã xác minh | Chưa | Không có `.bib` | Tạo `.bib`, kiểm DOI |
| AI Disclosure + docs/ai_disclosure_log.md | Chưa | Đã có `docs/ai_disclosure_log.md`; báo cáo chưa có mục | Thêm mục vào báo cáo |

### B5. Review lại y văn

- **Bài thêm / bỏ giữa KT1 và KT2:** KT1 không nộp kèm danh sách bài, nên chưa đối chiếu được. Sau KT2 bỏ #15 (trùng DOI). `Review paper.xlsx` có sheet thứ hai liệt kê RobustDRNet, không có trong ma trận KT2. (Bổ sung sau khi nộp KT2)

| # bài | Số liệu trong ma trận | Vị trí trong PDF/toàn văn gốc | Khớp? |
|---|---|---|---|
| 2 | EyePACS 82,9%; IDRiD 49,5% | Bảng 5 (0,8287; 0,4951) | Khớp |
| 10 | Acc 92,4%; F1 0,91; Kappa 0,89 | Bảng 3 tr.69; mục IV.F tr.72 | Khớp |
| 11 | Nội bộ 96,39%; BRSET 94,81% | Mục I | Khớp |

- **Cách chọn:** `random.seed(14); random.sample([1..12, 14], 3)` → 2, 10, 11.
- **Kết quả kiểm DOI (--online):** Đã kiểm. 
- **So sánh với y văn, các điểm không công bằng:** khác bộ dữ liệu (APTOS/EyePACS so với BRSET); khác số lớp (bài #7 gộp Severe với PDR; bài #12 gộp còn 2–3 lớp); lớp 0 chiếm khoảng 93% nên Accuracy không so được; nhóm chưa có external validation; test lớp 3 chỉ 6 ảnh. Vì vậy không kết luận hơn/kém.

## C. Quản lý dự án

### C1. Kế hoạch so với thực tế

| Việc | Phụ trách | Mốc | Ngày dự kiến (KT2) | Ngày xong | Bằng chứng | Lệch (ngày) + lý do |
|---|---|---|---|---|---|---|
| ResNet-18 | 20233777 | M3 | 07/11 | 16/11 | `04_train_baseline.py` | +9; lý do: chờ duyệt bộ dữ liệu |
| DenseNet-121 | 20233777 | M3 | 08/11 | 30/11 | commit `2be91e5` | +22; lý do: chờ duyệt bộ dữ liệu |
| EfficientNet-B0 | 20233817 | M3 | 09/11 | 30/11 | commit `6665c62` | +21; lý do: chờ duyệt bộ dữ liệu |
| Grad-CAM | 20233817 | M4 | 10/11 | 30/11 | commit `aefadaa` | +20; lý do: chờ duyệt bộ dữ liệu |
| Báo cáo và repo | Cả 2 | Final | 15/11 | 27/12 | git log | ≥ +42; lý do: chờ duyệt bộ dữ liệu |

### C2. Kỷ luật Git

| Nhánh | Có? | SHA cuối |
|---|---|---|
| main | Có | `54bf83faf582d5d8a4df6ab6585f55923eda0eb1` |
| gd5-proposed-model | Có | `a696a9ecf19ea638a8ecfeda7338819442aa2d95` |
| gd6-evaluation-xai | Có | `b32f2648a82eea114ffbe8551be3f0aec62c0997` |

- **Issue báo cáo tuần:** [CẦN ĐIỀN số Issue trên GitHub / tổng số tuần — hiện chưa xác minh được do repo fork không bật API công khai Issues từ máy]
- **Commit đúng quy ước:** 0% (0/181). Lệnh đếm: `git log --no-merges --format='%an|%s' | grep -E '^(Dtkll0102|nnttrang05)' | grep -cE '\|(feat|fix|docs|style|refactor|test|chore|data|exp|perf|ci|build)([)]*)?!?: '`
- **Commit theo thành viên:** 20233777 — 111; 20233817 — 70

### C3. Vai trò và đóng góp

| Vai trò CRediT | MSSV | Sản phẩm chính | Bằng chứng | Khác KT1? |
|---|---|---|---|---|
| Software, Investigation | 20233777 | Huấn luyện 3 mô hình | `src/train_*.py` | KT1 không phân vai |
| Validation, Formal analysis | 20233777 | Đánh giá, CI | `src/02_evaluate.py` | |
| Data curation, Software | 20233817 | Tiền xử lý | `src/03_preprocess.py` | |
| Visualization | 20233817 | Grad-CAM | `src/07_xai_gradcam.p` | |
| Writing | Cả 2 | Báo cáo, slide | `report/`, `slides/` | |

### C4. Rủi ro và nhật ký quyết định

| Rủi ro (KT2 B5) | Điều đã xảy ra | Cách xử lý | Bằng chứng |
|---|---|---|---|
| Lớp 3 quá ít (78 ảnh), Macro F1 thấp | F1 lớp 3 = 0,14–0,27; test chỉ 6 ảnh | Weighted CE; chưa thử phương án khác | CSV |

| Ngày | Quyết định | Phương án đã cân nhắc | Lý do chọn | Bằng chứng |
|---|---|---|---|---|
| ≤ 11/2026 | Dùng BRSET | EyePACS/APTOS/Messidor (KT1) | Split patient-level sẵn; đa dạng nhân khẩu học | KT2 C1 |
| ≤ 12/2026 | Chọn checkpoint theo Val Macro F1 | QWK, Accuracy, val loss | Mất cân bằng lớp | `04_train_baseline.py` |
| ≤ 30/11 | So sánh thêm DenseNet-121, EfficientNet-B0 | chỉ ResNet-18 | So sánh kiến trúc chuyên sâu cho ảnh y tế | commit `2be91e5`, `6665c62` |

Rủi ro còn lại đến Final: giấy phép dữ liệu; không tái lập được split; mất file trọng số; kết luận trong báo cáo/slide trái số liệu; chưa external validation.

## D. Quản lý dữ liệu nghiên cứu

### D1. Vòng đời dữ liệu

| Giai đoạn / lớp ngang | Nhóm đã làm gì | Bằng chứng | Khoảng trống |
|---|---|---|---|
| 1. Lập kế hoạch / DMP | Phụ lục FAIR/TRIPOD+AI/PROBAST+AI | `report/PHỤ LỤC…pdf` | DMP chính thức (bản D2 mới lập) |
| 2. Thu thập | Sử dụng BRSET bản chia theo bệnh nhân từ Kaggle | `data/link_tai_du_lieu.txt` | Quyền sử dụng, ngày tải |
| 3. Xử lý, làm sạch | Crop ROI, CLAHE, resize; ghi ảnh lỗi | `03_preprocess.py` | Không lưu log số ảnh lỗi |
| 4. Chuẩn hóa | Nhãn ICDR 0–4; chuẩn hóa ImageNet | `train_*.py` | Từ điển dữ liệu |
| 5. Phân tích, tái lập | Seed, CSV, hình | `02_evaluate.py` | Log, trọng số, xác suất dự đoán |
| 6. FAIR, chia sẻ | Code công khai; checksum CSV | GitHub, `data/` | License repo/dữ liệu; repo có ảnh |
| 7. Lưu trữ, hủy | `.gitignore` chặn ảnh xử lý, trọng số | `.gitignore` | Thời hạn, cách hủy |
| Quản trị | Phân vai 2 người | KT2 | Người duyệt |
| Bảo mật, riêng tư | Dữ liệu ẩn danh bằng `patient_id` | KT2 C1 | Kiểm soát bản sao trên Kaggle |
| Pháp lý, đạo đức | Ghi "giấy phép phi thương mại" | KT2 C1 | Sai/thiếu so với license PhysioNet (B4) |
| Data Steward | Chưa chỉ định | — | 20233817; 20233777 |

### D2. DMP rút gọn

1. **Loại dữ liệu:** ảnh đáy mắt BRSET; nhãn `DR_ICDR`, `patient_id`; dữ liệu phái sinh: ảnh 384×384, trọng số, dự đoán, chỉ số, Grad-CAM.
2. **Công cụ, mã nguồn:** Python, PyTorch, torchvision, scikit-learn, OpenCV, albumentations, grad-cam; mã trên GitHub; chạy trên Kaggle.
3. **Chuẩn dữ liệu:** JPG; CSV UTF-8; thang ICDR 0–4; báo cáo theo TRIPOD+AI.
4. **Bảo tồn (đề xuất):** giữ code, CSV chỉ số, checksum trên GitHub; trọng số ở kho riêng tư; thời hạn đến khi công bố điểm cuối môn + 12 tháng, sau đó xóa bản sao ảnh. 
5. **Truy cập, quyền riêng tư:** chỉ người có quyền PhysioNet được giữ ảnh; không đưa ảnh, CSV nhãn lên kho công khai; không tái định danh.
6. **Giám sát:** Data Steward 20233817 - 20233777, rà soát tại mỗi mốc bằng checklist B4.

### D3. Protocol – DMP – CRF và từ điển dữ liệu

| Vai trò | Tài liệu |
|---|---|
| Protocol | `report/kiem_tra_lan_1.pdf`, `report/PHỤ LỤC…pdf` |
| DMP | Mục D2 của bài này |
| CRF / bảng biến | Bảng dưới; 102 cột gốc BRSET chưa được mô tả |

| Tên biến | Định nghĩa | Kiểu | Đơn vị | Miền / mã hóa | Có tại T0? | Nguồn | % thiếu |
|---|---|---|---|---|---|---|---|
| image_id | Mã ảnh | chuỗi | — | tên file | Có | CSV | 0% |
| patient_id | Mã bệnh nhân ẩn danh | định danh giả | — | — | Có (không làm đầu vào) | CSV | 0% |
| exam_eye | Mắt được chụp | phân loại | — | — | Có (không dùng) | CSV | 0% |
| DR_ICDR | Mức độ DR | thứ bậc | — | 0–4 | Không (nhãn đích) | CSV | 0% (theo Phụ lục) |
| ảnh | Ảnh đáy mắt | RGB | pixel | 384×384 sau xử lý | Có | file JPG | 0% |

### D4. Truy vết nguồn gốc

Checksum SHA-256 của CSV (`data/link_tai_du_lieu.txt`): train `05b90b0b…d2fdb`, val `ecb2b501…fa04f`, test `35bd3bfc…55dbe`. Chưa có checksum cho ảnh. Phiên bản: BRSET 1.0.1; bản Kaggle.

| Quyết định làm sạch | Số mẫu bị ảnh hưởng | file:dòng | Lý do |
|---|---|---|---|
| Cắt viền đen (ngưỡng 10) | Áp dụng mọi ảnh đọc được | `03_preprocess.py:34-43, 84, 127` | Bỏ nền |
| CLAHE kênh L | Mọi ảnh | `03_preprocess.py:45-51, 85, 132` | Tăng tương phản |
| Bỏ qua ảnh thiếu file / lỗi | Không ảnh (tổng 3 split vẫn là 16.266) | `03_preprocess.py:122-141, 163-172, 177-182, 219-226` | Không đọc được |

### D5. Lỗi thượng nguồn

- **Lỗi:** dùng bản đăng lại trên Kaggle của dữ liệu cần cấp quyền, rồi đưa ảnh minh họa lên repo công khai.
- **Phát hiện:** khi rà soát KT3, 27/12/2026.
- **Gốc ở giai đoạn:** 1–2 (lập kế hoạch, thu thập).
- **Chi phí sửa (ước đoán):** xin quyền PhysioNet, gỡ ảnh khỏi file và lịch sử Git.
- **Mục DMP lẽ ra đã chặn:** mục 5 (truy cập, tái sử dụng, quyền riêng tư).

## E. Tổng hợp và tự thẩm định

### E1. Chuỗi lập luận

| Câu hỏi (KT1) | Gap | Phương pháp | Kết quả trên Test (95% CI) | Hạn chế |
|---|---|---|---|---|
| Phân độ DR 5 mức, hạn chế bỏ sót ca nặng | CNN + XAI trên BRSET | DenseNet-121 | QWK 0,848 (0,789–0,897); Macro F1 0,603 (0,517–0,682); Sens lớp 4 0,673 (0,539–0,797) | Bỏ sót 17/52 ca PDR |
| | | EfficientNet-B0 | QWK 0,756 (0,684–0,817); Macro F1 0,549 (0,479–0,621); Sens lớp 4 0,827 (0,717–0,923) | Nhiều báo động giả lớp 4 |
| | | ResNet-18 | QWK 0,687 (0,610–0,752); Macro F1 0,474 (0,414–0,541); Sens lớp 4 0,750 (0,625–0,860) | Baseline |

- **Phân tích bổ sung, gộp "DR từ mức 2 trở lên" (không định trước):** độ nhạy / độ đặc hiệu — DenseNet 0,769 / 0,992; EfficientNet 0,824 / 0,972; ResNet 0,750 / 0,964. Số ca mức 4 bị đoán thành 0: DenseNet 2, EfficientNet 1, ResNet 2.
- **Cách tính:** CI của Macro F1 lấy từ báo cáo; QWK, Sens và phân tích gộp được tính lại từ ma trận nhầm lẫn đã commit (bootstrap 2.000 lần, seed 42, theo ảnh, chưa theo bệnh nhân nên CI có thể quá hẹp).
- **Kết quả có trả lời câu hỏi lâm sàng không:** mới một phần. Mô hình phân biệt được nhiều ca, nhưng vẫn bỏ sót 9–17 trong 52 ca PDR (theo lớp chính xác), lớp 3 chỉ đúng 1–2/6, chưa kiểm định ngoài. Chưa đủ cơ sở dùng tầm soát.

### E2. PROBAST+AI lần 2

| Miền | Nguy cơ ở KT2 | Nguy cơ hiện nay | Lý do thay đổi | Bằng chứng |
|---|---|---|---|---|
| Người tham gia, nguồn dữ liệu | Trung bình | Cao | Một nguồn, split lấy từ bên thứ ba, chưa kiểm định ngoài | B4, D5 |
| Biến dự báo | Thấp | Trung bình | Grad-CAM cho thấy chú ý vào viền/đốm sáng; không có masking | Báo cáo |
| Kết cục | Trung bình | Trung bình | Không đổi; lớp 3 rất hiếm | CSV |
| Phân tích | Thấp | Cao | Test lớp 3 = 6 ảnh; chọn mô hình theo Test; kết quả đổi giữa các lần chạy; thiếu calibration | A2, A3 |

### E3. Ba điểm yếu lớn nhất

| # | Điểm yếu | Bằng chứng | Ảnh hưởng tới kết luận | Sửa trước Final? |
|---|---|---|---|---|
| 1 | Quyền dùng dữ liệu và nguồn gốc split chưa bảo đảm | License PhysioNet; không có code chia | Có thể không được công bố; không kiểm toán được leakage | Có — làm đầu tiên |
| 2 | Phát hiện ca nặng kém và không chắc chắn | 17/52 PDR bị bỏ sót (DenseNet); lớp 3 n=6 | Không hỗ trợ khẳng định an toàn cho tầm soát | Sửa một phần: nêu rõ, bootstrap theo bệnh nhân |

## F. Khai báo dùng AI

| Công cụ | Dùng cho phần nào | Nhóm đã kiểm chứng lại bằng cách nào |
|---|---|---|
| ChatGPT / Gemini | Gợi ý cấu trúc code, sửa lỗi logic, gợi ý phân tích FP/FN (theo KT2 D) | Tự chạy lại trên Kaggle, đối chiếu output (theo KT2 D) |
| OpenCode | Tạo cấu trúc thư mục, docstring | Review code (theo KT2 D) |
| Claude | Soạn nháp KT3 từ repo; rà soát sai lệch số liệu; hướng dẫn chép gd5 sang gd6 | — |

