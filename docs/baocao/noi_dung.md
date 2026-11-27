::cover
**TRƯỜNG ĐẠI HỌC GIAO THÔNG VẬN TẢI**
**KHOA CÔNG NGHỆ THÔNG TIN**

!!**BÀI TẬP LỚN**
**HỌC PHẦN THỊ GIÁC MÁY TÍNH**

!!**ĐỀ TÀI**
**Nhận diện biển số xe Việt Nam bằng học sâu: baseline từ đầu và transfer learning**



Giảng viên hướng dẫn: [Họ và tên giảng viên]

Lớp: [Mã lớp]          Nhóm: [Số nhóm]

**Sinh viên thực hiện:**
[Họ và tên sinh viên 1] – [Mã sinh viên]
[Họ và tên sinh viên 2] – [Mã sinh viên]
[Họ và tên sinh viên 3] – [Mã sinh viên]



**Hà Nội, 2026**
::end

::title TÓM TẮT

Báo cáo trình bày hệ thống nhận diện biển số xe Việt Nam gồm hai giai đoạn: phát hiện vị trí biển số và đọc chuỗi ký tự trên biển. Chiến lược xây dựng mô hình được tổ chức theo hai hướng: **baseline huấn luyện từ đầu** và **transfer learning**. Với mỗi bài toán, có một mô hình baseline nhỏ và hai mô hình transfer:

- **Phát hiện biển số:** baseline YOLOv8n from-scratch; transfer YOLOv8n COCO; transfer YOLOv11s COCO.
- **Nhận dạng ký tự:** baseline CRNN nhỏ from-scratch; transfer VietOCR; transfer PARSeq.

Bộ dữ liệu gồm 4.018 ảnh cho phát hiện và 5.244 crop biển số cho nhận dạng. Tập nhãn nhận dạng được chia theo nhóm (nguồn ảnh và chuỗi biển) để tránh rò rỉ dữ liệu. Sáu mô hình được huấn luyện tuần tự trong khoảng 10 giờ 12 phút và đánh giá trên cùng tập kiểm tra. Trên tập test, ba detector đạt mAP@0,5 lần lượt 0,903 (YOLOv8n scratch), 0,906 (YOLOv8n COCO) và 0,907 (YOLOv11s); YOLOv8n COCO có mAP@0,5:0,95 cao nhất (0,716). Với nhận dạng, CRNN baseline đạt 31,24%, VietOCR 68,57% và PARSeq 86,48% (CER 3,13%); hậu xử lý hiện làm giảm nhẹ kết quả của cả ba. Tổ hợp YOLOv8n COCO + PARSeq xử lý khoảng 322 ms/ảnh, còn YOLOv11s + PARSeq khoảng 411 ms/ảnh trên GPU RTX 3060 Laptop. Hệ thống được đóng gói thành ứng dụng web demo (FastAPI và React).

**Từ khóa:** nhận diện biển số xe, học sâu, transfer learning, YOLO, CRNN, VietOCR, PARSeq.

::title LỜI NÓI ĐẦU

Nhận diện biển số xe tự động là bài toán có nhiều ứng dụng trong giám sát giao thông, quản lý bãi đỗ và kiểm soát ra vào. Với biển số Việt Nam, bài toán có thêm khó khăn do nhiều thế hệ định dạng cùng lưu hành, biển một dòng và hai dòng, cùng điều kiện chụp thường nghiêng, mờ hoặc ngược sáng.

Báo cáo được tổ chức theo chiến lược so sánh giữa **huấn luyện từ đầu** và **transfer learning**. Mỗi bài toán có một mô hình baseline nhỏ để kiểm chứng pipeline và làm mốc dưới, cùng hai mô hình transfer để đánh giá lợi ích của trọng số pretrained và kiến trúc lớn hơn.

Chúng em xin gửi lời cảm ơn đến [giảng viên hướng dẫn] đã hướng dẫn và góp ý trong quá trình thực hiện. Do thời gian và tài nguyên phần cứng có hạn, báo cáo không tránh khỏi thiếu sót; chúng em mong nhận được ý kiến đóng góp.

::title0 MỤC LỤC

::toc

::title0 DANH MỤC CÁC TỪ VIẾT TẮT

::table
| Từ viết tắt | Ý nghĩa |
|---|---|
| ALPR | Automatic License Plate Recognition: nhận diện biển số xe tự động |
| AMP | Automatic Mixed Precision: huấn luyện với độ chính xác hỗn hợp |
| AP | Average Precision: độ chính xác trung bình theo một ngưỡng IoU |
| BiLSTM | Bidirectional Long Short-Term Memory: mạng hồi quy hai chiều |
| BN | Batch Normalization: chuẩn hóa theo lô |
| CER | Character Error Rate: tỷ lệ lỗi ký tự |
| CNN | Convolutional Neural Network: mạng nơ-ron tích chập |
| CRNN | Convolutional Recurrent Neural Network: mạng tích chập kết hợp hồi quy |
| CTC | Connectionist Temporal Classification: phân loại thời gian liên kết |
| FN, FP, TP | số âm tính giả, dương tính giả, dương tính thật |
| IoU | Intersection over Union: tỷ lệ giao trên hợp của hai hộp |
| mAP | mean Average Precision: độ chính xác trung bình trên các lớp |
| NMS | Non-Maximum Suppression: loại bỏ hộp trùng lặp |
| OCR | Optical Character Recognition: nhận dạng ký tự quang học |
| PARSeq | Permuted Autoregressive Sequence model: mô hình chuỗi tự hồi quy hoán vị |
| TTA | Test-Time Augmentation: tăng cường dữ liệu khi suy luận |
| ViT | Vision Transformer: bộ mã hóa Transformer cho ảnh |
| YOLO | You Only Look Once: họ mô hình phát hiện một giai đoạn |

::title0 DANH MỤC HÌNH ẢNH

::lof

::title0 DANH MỤC BẢNG BIỂU

::lot

# 1. GIỚI THIỆU BÀI TOÁN

## 1.1. Bối cảnh và lý do chọn đề tài

Biển số xe là định danh duy nhất và có giá trị pháp lý của mỗi phương tiện. Nhận diện biển số tự động cho phép số hóa nhiều nghiệp vụ như giám sát giao thông, quản lý bãi đỗ, thu phí và kiểm soát ra vào. Biển số Việt Nam có nhiều đặc thù:

- biển ô tô và xe máy khác nhau về số dòng, số ký tự và tỷ lệ kích thước;
- nhiều thế hệ định dạng cùng lưu hành [1];
- biển xe máy điện có sê-ri riêng (MĐ), biển quân đội và ngoại giao có cấu trúc khác;
- ảnh chụp thực tế thường nghiêng, mờ, ngược sáng hoặc bị che khuất.

Vì vậy, bài toán cần một hệ thống được huấn luyện và hậu xử lý riêng cho biển số Việt Nam. Đề tài chọn hướng hai giai đoạn: phát hiện vị trí biển số, sau đó nhận dạng chuỗi ký tự trên vùng biển đã cắt.

## 1.2. Mục tiêu và phạm vi

Đề tài có bốn mục tiêu:

- xây dựng bộ dữ liệu ảnh và nhãn cho bài toán phát hiện biển số và nhận dạng ký tự;
- tổ chức chiến lược mô hình gồm **một baseline huấn luyện từ đầu và hai mô hình transfer** cho mỗi bài toán;
- huấn luyện, đánh giá và so sánh 6 mô hình trên cùng tập kiểm tra;
- xây dựng pipeline end-to-end và ứng dụng web demo.

Phạm vi là xử lý ảnh tĩnh. Đề tài chưa xử lý video thời gian thực và chưa theo dõi phương tiện qua các khung hình.

## 1.3. Đầu vào và đầu ra

Đầu vào là một ảnh màu chụp phương tiện. Đầu ra là danh sách các biển số được phát hiện, mỗi biển gồm các trường trong Bảng 1 - 1.

::table Bảng 1 - 1. Các trường thông tin đầu ra cho mỗi biển số
| Trường | Ý nghĩa | Ví dụ |
|---|---|---|
| Hộp bao | Vị trí biển trên ảnh gốc | tọa độ góc trên trái và dưới phải |
| Độ tin cậy phát hiện | Điểm số của detector | 0,00–1,00 |
| Chuỗi thô | Chuỗi OCR trước khi chuẩn hóa | 29N152644 |
| Chuỗi chuẩn hóa | Chuỗi đã sửa lỗi và định dạng | 29N-152.44 |
| Loại biển | Ô tô, xe máy, xe máy điện, quân đội, ngoại giao | ô tô |
| Độ tin cậy OCR | Trung bình độ tin cậy các ký tự | 0,95 |

## 1.4. Đặc điểm biển số xe Việt Nam

Biển số Việt Nam được quy định theo Thông tư 24/2023/TT-BCA [1] và các quy định trước đó vẫn còn lưu hành. Bảng 1 - 2 tóm tắt các dạng biển mà hệ thống nhận diện.

::table Bảng 1 - 2. Các dạng biển số được hệ thống nhận diện
| Loại biển | Định dạng hiển thị | Số ký tự | Đặc điểm |
|---|---|---|---|
| Ô tô một dòng | 30A-123.45 | 8 | biển rộng, tỷ lệ rộng/cao lớn |
| Ô tô sê-ri đặc biệt | 29LD-123.45 | 9 | sê-ri LD, KT, CD, RM, MK, DA, HC, TĐ, LB |
| Ô tô cũ 4 chữ số | 30A-1234 | 7 | trùng số ký tự với xe máy 3 chữ số cũ |
| Xe máy đời mới | 29-AA-123.45 | 9 | sê-ri hai chữ cái, từ 2023 |
| Xe máy 5 chữ số | 59-X1-123.45 | 9 | hai dòng, giai đoạn 2010–2023 |
| Xe máy 4 chữ số cũ | 29-P4-1234 | 8 | hai dòng, trùng số ký tự với ô tô 5 chữ số |
| Xe máy 3 chữ số cũ | 29-115-P4 | 7 | hai dòng, bố cục 2/5 |
| Xe máy điện | 29-MĐ1-123.45 | 10 | sê-ri MĐ; sê-ri mới MA, MB, MC |
| Quân đội | TM-25-76 | 6–7 | hai chữ cái và 4–5 chữ số, nhóm 2-2 |
| Ngoại giao | 29-506-NN-15 | 9–10 | sê-ri NG, NN, QT, CV |

Hình dạng biển là tín hiệu quan trọng để phân biệt ô tô và xe máy cũ khi nhiều định dạng có cùng số ký tự. Hệ thống kết hợp số ký tự từng dòng, hình dạng biển và màu nền để chọn định dạng.

## 1.5. Thách thức chính

- **Điều kiện chụp:** góc nghiêng, khoảng cách, phản chiếu và biến dạng phối cảnh.
- **Biển bị cắt hoặc che khuất:** crop thiếu ký tự làm OCR đọc sai, thừa hoặc thiếu.
- **Ký tự dễ nhầm:** 0–O–D–Q, 8–B, 5–S, 6–9–8, H–N–M.
- **Nền phức tạp:** lưới tản nhiệt, kính xe hoặc chữ trên thân xe.
- **Nhập nhằng định dạng:** ô tô và xe máy cũ có cùng số ký tự, chỉ khác bố cục và hình dạng.

# 2. CƠ SỞ LÝ THUYẾT VÀ PHƯƠNG PHÁP

## 2.1. Phát hiện đối tượng một giai đoạn

Phát hiện một giai đoạn dự đoán đồng thời vị trí và lớp trên các bản đồ đặc trưng. Họ YOLO [2] là đại diện tiêu biểu với tốc độ suy luận cao. Đề tài dùng YOLOv8 [3] và YOLO11 [4], khởi tạo từ trọng số COCO [5] cho hai mô hình transfer; baseline YOLOv8n được huấn luyện từ đầu với cùng kiến trúc và lịch.

Hai hộp được coi là khớp khi IoU = |A ∩ B| / |A ∪ B| đạt ngưỡng. Các hộp trùng lặp được loại bằng NMS. Chỉ số mAP dùng nội suy 11 điểm của PASCAL VOC [17]; mAP@0,5:0,95 là trung bình AP tại 10 ngưỡng IoU từ 0,50 đến 0,95.

### 2.1.1. Kiến trúc YOLOv8n scratch

YOLOv8n scratch dùng kiến trúc YOLOv8n nguyên bản nhưng khởi tạo ngẫu nhiên. Mô hình gồm backbone CSPDarknet, neck PAN-FPN và head decoupled anchor-free. Backbone dùng các khối **C2f** để tăng luồng gradient; các lớp Conv stride 2 tạo các mức đặc trưng P1–P5. Khối **SPPF** ở P5 gộp thông tin đa tỉ lệ. Neck PAN-FPN gồm nhánh top-down tạo **FPN P4** trung gian rồi **Neck P3**, sau đó nhánh bottom-up tạo **Neck P4** và **Neck P5**. Head dự đoán trực tiếp hộp và lớp tại ba mức Neck P3/P4/P5, dùng DFL với `reg_max = 16`, không dùng anchor. Với input 640, mô hình có **3,16 triệu tham số** và khoảng **8,7 GFLOPs**.

::figure hinh/f21_yolov8n_arch.png | Hình 2 - 1. Kiến trúc tổng quan YOLOv8n dùng cho cả scratch và COCO; head nhận Neck P3/P4/P5 và decode ra 5×8400 | 15.5

::table Bảng 2 - 1. Luồng tensor đầy đủ của YOLOv8n scratch (input 640)
| Stage | Module | Kích thước đầu vào | Kích thước ra |
|---|---|---|---|
| Input | ảnh RGB | 3×640×640 | 3×640×640 |
| P1 | Conv 3×3 s2, 16 kênh | 3×640×640 | 16×320×320 |
| P2 | Conv 3×3 s2, 32 kênh; C2f | 16×320×320 | 32×160×160 |
| P3 | Conv 3×3 s2, 64 kênh; C2f | 32×160×160 | 64×80×80 |
| P4 | Conv 3×3 s2, 128 kênh; C2f | 64×80×80 | 128×40×40 |
| P5 | Conv 3×3 s2, 256 kênh; C2f; SPPF | 128×40×40 | 256×20×20 |
| FPN P4 (trung gian) | Upsample P5, concat P4, C2f | P5 256×20×20; P4 128×40×40 | 128×40×40 |
| Neck P3 (out) | Upsample FPN P4, concat P3, C2f | FPN P4 128×40×40; P3 64×80×80 | 64×80×80 |
| Neck P4 (out) | Conv s2 từ Neck P3, concat FPN P4, C2f | Neck P3 64×80×80; FPN P4 128×40×40 | 128×40×40 |
| Neck P5 (out) | Conv s2 từ Neck P4, concat P5, C2f | Neck P4 128×40×40; P5 256×20×20 | 256×20×20 |
| Head P3 | Detect decoupled, DFL | 64×80×80 | 65×80×80 |
| Head P4 | Detect decoupled, DFL | 128×40×40 | 65×40×40 |
| Head P5 | Detect decoupled, DFL | 256×20×20 | 65×20×20 |
| Detect (decode) | Tổng hợp 3 head, decode | 65×80×80; 65×40×40; 65×20×20 | 5×8400 (4 tọa độ + 1 lớp) |

Đầu ra head có 65 kênh cho mỗi vị trí: 64 kênh phân phối DFL (4 cạnh × 16 bin) và 1 kênh xác suất lớp `license_plate`. Sau decode, lớp `Detect` trả tensor **5×8400** cho 1 lớp biển số: 4 tọa độ hộp + 1 xác suất lớp; 8400 = 6400 + 1600 + 400 (từ P3/P4/P5). Đây là output trước NMS; sau NMS số hộp thay đổi theo ảnh.

### 2.1.2. Kiến trúc YOLOv8n COCO

YOLOv8n COCO dùng **cùng kiến trúc và luồng tensor** với YOLOv8n scratch (Hình 2 - 1, Bảng 2 - 1); điểm khác duy nhất là trọng số khởi tạo từ COCO và head được thay cho 1 lớp biển số. Mô hình có **3,14 triệu tham số**, khoảng **8,7 GFLOPs**, đóng vai trò transfer 1.

::table Bảng 2 - 2. Luồng tensor đầy đủ của YOLOv8n COCO (input 640)
| Stage | Module | Kích thước đầu vào | Kích thước ra |
|---|---|---|---|
| Input | ảnh RGB | 3×640×640 | 3×640×640 |
| P1 | Conv 3×3 s2, 16 kênh | 3×640×640 | 16×320×320 |
| P2 | Conv 3×3 s2, 32 kênh; C2f | 16×320×320 | 32×160×160 |
| P3 | Conv 3×3 s2, 64 kênh; C2f | 32×160×160 | 64×80×80 |
| P4 | Conv 3×3 s2, 128 kênh; C2f | 64×80×80 | 128×40×40 |
| P5 | Conv 3×3 s2, 256 kênh; C2f; SPPF | 128×40×40 | 256×20×20 |
| FPN P4 (trung gian) | Upsample P5, concat P4, C2f | P5 256×20×20; P4 128×40×40 | 128×40×40 |
| Neck P3 (out) | Upsample FPN P4, concat P3, C2f | FPN P4 128×40×40; P3 64×80×80 | 64×80×80 |
| Neck P4 (out) | Conv s2 từ Neck P3, concat FPN P4, C2f | Neck P3 64×80×80; FPN P4 128×40×40 | 128×40×40 |
| Neck P5 (out) | Conv s2 từ Neck P4, concat P5, C2f | Neck P4 128×40×40; P5 256×20×20 | 256×20×20 |
| Head P3 | Detect decoupled, DFL | 64×80×80 | 65×80×80 |
| Head P4 | Detect decoupled, DFL | 128×40×40 | 65×40×40 |
| Head P5 | Detect decoupled, DFL | 256×20×20 | 65×20×20 |
| Detect (decode) | Tổng hợp 3 head, decode | 65×80×80; 65×40×40; 65×20×20 | 5×8400 (4 tọa độ + 1 lớp) |

Sau decode, lớp `Detect` của YOLOv8n COCO cũng trả **5×8400** cho 1 lớp biển số (4 tọa độ + 1 xác suất lớp), trước NMS.

### 2.1.3. Kiến trúc YOLOv11s COCO

YOLOv11s COCO thay khối C2f bằng **C3k2** và bổ sung **C2PSA** sau SPPF. C3k2 chia nhánh nhiều hơn để tăng dung lượng đặc trưng; C2PSA áp dụng attention theo vị trí/kênh, giúp mô hình tập trung vào vùng biển. Backbone rộng hơn (hệ số width 0,50), neck vẫn là PAN-FPN và head vẫn là decoupled anchor-free. Với input 640, mô hình có **9,43 triệu tham số** và khoảng **21,4 GFLOPs**, khởi tạo từ COCO và đóng vai trò transfer 2. Kiến trúc tổng quan ở Hình 2 - 2.

::figure hinh/f22_yolov11s_arch.png | Hình 2 - 2. Kiến trúc tổng quan YOLOv11s với C3k2, SPPF, C2PSA và decode 5×8400 | 15.5

::table Bảng 2 - 3. Luồng tensor đầy đủ của YOLOv11s COCO (input 640)
| Stage | Module | Kích thước đầu vào | Kích thước ra |
|---|---|---|---|
| Input | ảnh RGB | 3×640×640 | 3×640×640 |
| P1 | Conv 3×3 s2, 32 kênh | 3×640×640 | 32×320×320 |
| P2 | Conv 3×3 s2, 64 kênh; C3k2 | 32×320×320 | 128×160×160 |
| P3 | Conv 3×3 s2, 128 kênh; C3k2 | 128×160×160 | 256×80×80 |
| P4 | Conv 3×3 s2, 256 kênh; C3k2 | 256×80×80 | 256×40×40 |
| P5 | Conv 3×3 s2, 512 kênh; C3k2; SPPF; C2PSA | 256×40×40 | 512×20×20 |
| FPN P4 (trung gian) | Upsample P5, concat P4, C3k2 | P5 512×20×20; P4 256×40×40 | 256×40×40 |
| Neck P3 (out) | Upsample FPN P4, concat P3, C3k2 | FPN P4 256×40×40; P3 256×80×80 | 128×80×80 |
| Neck P4 (out) | Conv s2 từ Neck P3, concat FPN P4, C3k2 | Neck P3 128×80×80; FPN P4 256×40×40 | 256×40×40 |
| Neck P5 (out) | Conv s2 từ Neck P4, concat P5, C3k2 | Neck P4 256×40×40; P5 512×20×20 | 512×20×20 |
| Head P3 | Detect decoupled, DFL | 128×80×80 | 65×80×80 |
| Head P4 | Detect decoupled, DFL | 256×40×40 | 65×40×40 |
| Head P5 | Detect decoupled, DFL | 512×20×20 | 65×20×20 |
| Detect (decode) | Tổng hợp 3 head, decode | 65×80×80; 65×40×40; 65×20×20 | 5×8400 (4 tọa độ + 1 lớp) |

Sau decode, lớp `Detect` của YOLOv11s cũng trả **5×8400** cho 1 lớp biển số (4 tọa độ + 1 xác suất lớp), trước NMS.

### 2.1.4. So sánh ba kiến trúc detector

::table Bảng 2 - 4. So sánh ba mô hình phát hiện
| Tiêu chí | YOLOv8n scratch | YOLOv8n COCO | YOLOv11s COCO |
|---|---|---|---|
| Khởi tạo | random | COCO | COCO |
| Khối backbone | C2f | C2f | C3k2 + C2PSA |
| Hệ số width | 0,25 | 0,25 | 0,50 |
| Tham số | 3,16M | 3,14M | 9,43M |
| GFLOPs @640 | 8,7 | 8,7 | 21,4 |
| Vai trò | baseline | transfer 1 | transfer 2 |

## 2.2. Nhận dạng chuỗi ký tự

Biển số là chuỗi có độ dài thay đổi, nên nhận dạng là bài toán dự đoán chuỗi từ ảnh. Ba hướng được dùng:

- **CRNN** [6]: mạng tích chập trích đặc trưng theo chiều rộng ảnh, BiLSTM học ngữ cảnh và CTC [7] ánh xạ chuỗi đặc trưng thành ký tự mà không cần căn chỉnh. Baseline dùng CNN tự build, huấn luyện từ đầu.
- **VietOCR** [10]: backbone VGG19-BN [8] có chuẩn hóa theo lô [9] và Transformer encoder–decoder [11], khởi tạo từ trọng số tiếng Việt và fine-tune.
- **PARSeq** [12]: bộ mã hóa ViT [13] và bộ giải mã Transformer, huấn luyện với nhiều hoán vị thứ tự ký tự; khởi tạo từ trọng số chính thức và fine-tune.

### 2.2.1. Kiến trúc CRNN baseline

CRNN baseline nhận ảnh xám **1×32×128**, đi qua CNN tự build để tạo chuỗi đặc trưng theo chiều rộng, sau đó BiLSTM hai chiều học ngữ cảnh và CTC giải mã thành chuỗi ký tự. CNN giảm chiều cao về 1 và giữ 32 vị trí theo chiều rộng; mỗi vị trí có 512 đặc trưng. Tầng fully connected cho 33 đầu ra (32 ký tự + blank), huấn luyện bằng CTC với `blank = 0`. Mô hình có **10,03 triệu tham số** và không dùng pretrained. Kiến trúc tổng quan ở Hình 2 - 3.

::figure hinh/f23_crnn_arch.png | Hình 2 - 3. Kiến trúc CRNN baseline: CNN → BiLSTM → CTC | 15.5

::table Bảng 2 - 5. Luồng tensor của CRNN baseline
| Tầng | Cấu hình | Kích thước đầu vào | Kích thước ra |
|---|---|---|---|
| Input | ảnh xám | 1×32×128 | 1×32×128 |
| Conv1 | Conv 3×3, 1→64, BN, ReLU, MaxPool 2×2 | 1×32×128 | 64×16×64 |
| Conv2 | Conv 3×3, 64→128, BN, ReLU, MaxPool 2×2 | 64×16×64 | 128×8×32 |
| Conv3–4 | Conv 128→256, BN, ReLU; Conv 256→256, ReLU; MaxPool (2,1) | 128×8×32 | 256×4×32 |
| Conv5–6 | Conv 256→512, BN, ReLU; Conv 512→512, ReLU; MaxPool (2,1) | 256×4×32 | 512×2×32 |
| Conv7 | Conv 512→512, ReLU; MaxPool (2,1) | 512×2×32 | 512×1×32 |
| Sequence | bỏ chiều cao + BatchNorm1d(512) | 512×1×32 | 32×512 |
| BiLSTM | 2 lớp, hidden 256 mỗi chiều | 32×512 | 32×512 |
| FC + CTC | Linear 512→33; CTC blank=0 | 32×512 | chuỗi ≤32 ký tự |

Logits trước CTC của một mẫu có shape **32×33** (32 vị trí thời gian × 33 lớp); CTC giải mã thành chuỗi ≤32 ký tự.

### 2.2.2. Kiến trúc VietOCR

VietOCR dùng backbone **VGG19-BN** gồm 5 khối tích chập (số lớp 2–2–4–4–4), mỗi khối có BN, ReLU và AvgPool, sau đó là lớp 1×1 giảm 512→256 và duỗi thành chuỗi 64 token. Chuỗi này đi qua Transformer encoder–decoder: **6 lớp encoder và 6 lớp decoder**, `d_model = 256`, 8 đầu attention, FFN 2048. Đầu ra là phân phối trên vocab 36 token (32 ký tự biển số và 4 token đặc biệt), huấn luyện bằng cross-entropy. Mô hình có **37,5 triệu tham số**, khởi tạo từ pretrained tiếng Việt. Kiến trúc tổng quan ở Hình 2 - 4.

::figure hinh/f24_vietocr_arch.png | Hình 2 - 4. Kiến trúc VietOCR: VGG19-BN → Transformer encoder–decoder | 15.5

::table Bảng 2 - 6. Luồng tensor của VietOCR
| Tầng | Cấu hình | Kích thước đầu vào | Kích thước ra |
|---|---|---|---|
| Input | ảnh RGB | 3×32×128 | 3×32×128 |
| VGG block 1 | 2×Conv 3×3 (64) + BN + ReLU + AvgPool 2×2 | 3×32×128 | 64×16×64 |
| VGG block 2 | 2×Conv 3×3 (128) + BN + ReLU + AvgPool 2×2 | 64×16×64 | 128×8×32 |
| VGG block 3 | 4×Conv 3×3 (256) + BN + ReLU + AvgPool (2,1) | 128×8×32 | 256×4×32 |
| VGG block 4 | 4×Conv 3×3 (512) + BN + ReLU + AvgPool (2,1) | 256×4×32 | 512×2×32 |
| VGG block 5 | 4×Conv 3×3 (512) + BN + ReLU + AvgPool (1,1) | 512×2×32 | 512×2×32 |
| 1×1 conv + flatten | 512→256; duỗi 2×32 | 512×2×32 | 64×256 |
| Transformer encoder | 6 lớp, d=256, 8 head, FFN 2048 | 64×256 | 64×256 |
| Transformer decoder | 6 lớp, d=256, 8 head, cross-attention | 64×256 (encoder); seq×256 (target) | seq×256 |
| Output | Linear + softmax, vocab 36 | seq×256 | chuỗi ký tự |

Decoder trả chuỗi ẩn `seq×256`; lớp Linear + softmax cho logits `seq×36`, sau đó giải mã thành chuỗi ký tự.

### 2.2.3. Kiến trúc PARSeq

PARSeq dùng **ViT encoder** với patch 4×8 (128 token cho ảnh 32×128), embedding 384 chiều, 12 block và 6 head attention; MLP trong block có 1536 chiều. Bộ giải mã là **1 lớp Transformer với 12 head**, cross-attention với encoder, sinh ký tự theo cơ chế tự hồi quy và huấn luyện với nhiều hoán vị thứ tự ký tự. Đầu ra là 33 lớp (32 ký tự + token kết thúc), text embedding 35 token; khi suy luận dùng `refine_iters = 1`, độ dài nhãn tối đa 25. Mô hình có **23,8 triệu tham số**, khởi tạo từ pretrained scene text. Kiến trúc tổng quan ở Hình 2 - 5.

::figure hinh/f25_parseq_arch.png | Hình 2 - 5. Kiến trúc PARSeq: ViT encoder → decoder tự hồi quy | 15.5

::table Bảng 2 - 7. Luồng tensor của PARSeq
| Tầng | Cấu hình | Kích thước đầu vào | Kích thước ra |
|---|---|---|---|
| Input | ảnh RGB | 3×32×128 | 3×32×128 |
| Patch embedding | patch 4×8, stride 4×8, 384 chiều | 3×32×128 | 8×16 = 128 token ×384 |
| ViT encoder | 12 block, 6 head, MLP 1536 | 128×384 | 128×384 |
| Transformer decoder | 1 lớp, 12 head, cross-attention | 128×384 (encoder); 35×384 (text) | seq×384 |
| Head | Linear 384→33 | seq×384 | 33 lớp |
| Text embedding | 35 token ×384 | 35 token | 35×384 |
| Decode | tự hồi quy + hoán vị, refine 1, max length 25 | 33 lớp | chuỗi ký tự |

Với ảnh 32×128, logits của head có shape **26×33** (25 vị trí + token kết thúc); decoder tự hồi quy trả chuỗi ký tự.

### 2.2.4. So sánh kiến trúc nhận dạng

::table Bảng 2 - 8. So sánh ba kiến trúc nhận dạng
| Tiêu chí | CRNN baseline | VietOCR transfer | PARSeq transfer |
|---|---|---|---|
| Backbone | CNN tự build | VGG19-BN | ViT |
| Mô hình chuỗi | BiLSTM + CTC | Transformer encoder–decoder | Transformer decoder + hoán vị |
| Đầu vào | 1×32×128 | 3×32×128 | 3×32×128 |
| Pretrained | không | tiếng Việt | scene text |
| Tham số | 10,03M | 37,5M | 23,8M |
| Giải mã | greedy | attention | tự hồi quy |
| Vai trò | baseline | transfer 1 | transfer 2 |

Đánh giá nhận dạng dùng độ chính xác khớp hoàn toàn và CER (tổng khoảng cách Levenshtein chia tổng độ dài nhãn).

## 2.3. Transfer learning và tăng cường dữ liệu

Transfer learning khởi tạo mô hình từ trọng số đã học trên dữ liệu lớn rồi fine-tune trên dữ liệu biển số. Đề tài dùng ba nguồn pretrained: COCO cho YOLO, tiếng Việt cho VietOCR và scene text cho PARSeq. Baseline được huấn luyện từ đầu để làm mốc so sánh.

Tăng cường dữ liệu tạo thêm biến thể ảnh: xoay, co giãn, méo phối cảnh, đổi sáng và tương phản, nhiễu, mờ, nén JPEG và xóa vùng ngẫu nhiên. Các mô hình dùng AdamW [14], lịch OneCycle [15] và huấn luyện với độ chính xác hỗn hợp (AMP) [16].

## 2.4. Kỹ thuật bổ trợ trong pipeline

Ngoài phần chỉnh nghiêng/TTA và hậu xử lý định dạng, pipeline còn dùng các kỹ thuật sau:

- **Lọc hộp và chuẩn bị crop:** khử hộp trùng bằng IoU > 0,5 (giữ hộp có confidence cao hơn), bỏ hộp nhỏ hơn 4×4 px, cắt crop và đệm 2% mỗi cạnh để không mất mép biển.
- **Đo hình dạng biển:** tìm vùng sáng lớn nhất bằng Otsu + contour, đo tỉ lệ w/h của vùng biển (fallback về tỉ lệ crop nếu vùng sáng không đủ rõ), rồi phân thành `wide`, `car2row`, `carA`, `motoMid` hoặc `tall`. Train, đánh giá và suy luận dùng chung một hàm đo.
- **Tách/ghép biển hai dòng:** dùng hồ sơ chiếu ngang để tìm khe trắng hoặc valley gần tâm; tách dòng trên/dưới rồi ghép ngang thành một dòng. VietOCR thử cả ảnh gốc và ảnh tách dòng rồi chọn theo confidence (max-confidence hoặc shape + margin); CRNN và PARSeq dùng biến thể một dòng theo hình dạng.
- **Đếm ký tự từng dòng:** đếm connected component sau khi chuẩn hóa chiều cao, chỉ dùng khi điểm tách dòng đủ chắc. Hint này giúp phân biệt ô tô 3/5 với xe máy 4/4 và hỗ trợ bước sửa mâu thuẫn hình dạng.
- **Chỉnh nghiêng và thử hướng:** ước lượng góc nhỏ bằng hồ sơ chiếu; chỉ xoay khi góc từ 1° và điểm hồ sơ chiếu tăng ít nhất 2%. Chạy hướng 0° trước; nếu confidence ≥ 0,88 và chuỗi hợp lệ thì dừng, ngược lại thử thêm 90°, 180° và 270°. Kết quả được chọn theo confidence, tính hợp lệ định dạng và độ dài chuỗi.
- **Sửa lỗi ký tự theo confidence:** nếu chuỗi không khớp định dạng, thử xóa ký tự thừa hoặc 2 ký tự nhiễu, thay các cặp dễ nhầm (6↔9, 0↔O/Q/D, 1↔I/L/7, 8↔B, 5↔S, 2↔Z…), rồi sửa mã tỉnh; dừng khi chuỗi hợp lệ, tối đa 60 phép thử.
- **Sửa mâu thuẫn hình dạng:** nếu biển rộng/`car2row`/`carA` nhưng text lại là xe máy 9 ký tự và có ký tự confidence < 0,7, thử xóa ký tự không phải mã tỉnh để đưa về định dạng ô tô.
- **Hậu xử lý định dạng:** biểu thức chính quy theo các mẫu ở Bảng 1 - 2, sửa các ký tự không có trên biển dân sự (O→0, Q→0, I→1, J→1, W→V), kiểm tra mã tỉnh, chèn dấu phân cách và ghép biển hai dòng. Các nhánh 8 ký tự 3/5 so với 4/4 và 7 ký tự 3/4 so với 2/5 được xử lý riêng.
- **Phân loại màu biển:** dùng HSV và độ bão hoà để phân biệt biển trắng/vàng/xanh/đỏ, có ghi chú cho biển trắng bị ố vàng. Màu biển dùng cho hiển thị và gợi ý ngữ cảnh xe, không dùng trong metric OCR.
- **Bộ lọc chất lượng crop (chỉ demo):** MobileNetV3-Small phát hiện crop bị cắt/nửa biển; nếu xấu, giữ nguyên crop nhưng bỏ OCR và để `plate_text` rỗng. Bộ lọc này không dùng trong đánh giá/benchmark 6 mô hình.
- **Ngữ cảnh xe (chỉ demo):** YOLOv8n COCO phân xử ô tô/xe máy cho biển 8 ký tự nhập nhằng; không dùng trong đánh giá/benchmark 6 mô hình.

Về triển khai, API dùng model manager LRU để giới hạn VRAM, và trang So sánh chỉ chạy detector một lần cho mỗi detector rồi tái dùng box cho cả 3 OCR.

## 2.5. Lý do lựa chọn phương pháp

Chiến lược được tổ chức giống bài học sâu: một baseline nhỏ huấn luyện từ đầu để kiểm chứng pipeline và làm mốc dưới; hai mô hình transfer để đánh giá lợi ích của trọng số pretrained và kiến trúc lớn hơn. Với phát hiện, baseline và một mô hình transfer dùng cùng kiến trúc YOLOv8n, nhờ đó tách được ảnh hưởng của pretrained. Với nhận dạng, baseline CRNN nhỏ được so với VietOCR và PARSeq — hai mô hình lớn hơn có pretrained.

# 3. DỮ LIỆU VÀ QUY TRÌNH XỬ LÝ

## 3.1. Nguồn và quy mô dữ liệu

Dữ liệu là ảnh phương tiện do nhóm tự chụp từ camera, chỉ gồm ảnh JPG; không có khung hình từ video và không có ảnh HEIC. Bộ dữ liệu gồm ảnh toàn cảnh có hộp biển số và crop biển số kèm nhãn văn bản. Ảnh được chụp trực tiếp trong điều kiện thực tế, sau đó được gán nhãn và chia thành các tập train/validation/test. [Bổ sung: địa điểm, thời gian và thiết bị thu thập.]

::table Bảng 3 - 1. Thống kê dữ liệu
| Bộ dữ liệu | Tập | Số lượng | Ghi chú |
|---|---|---|---|
| Phát hiện | Train | 3.216 ảnh, 5.055 biển | 2.000 ảnh có một biển |
| Phát hiện | Validation | 401 ảnh, 619 biển | 2 ảnh không có biển |
| Phát hiện | Test | 401 ảnh, 591 biển | mọi ảnh có ít nhất một biển |
| Nhận dạng | Train | 4.195 crop | labels/train.txt |
| Nhận dạng | Validation | 524 crop | labels/val.txt |
| Nhận dạng | Test | 525 crop | labels/test.txt |

## 3.2. Gán nhãn và rà soát

Nhãn phát hiện được gán bằng LabelImg theo định dạng YOLO với một lớp license_plate. Dữ liệu bổ sung được xử lý bán tự động: chuyển đổi ảnh, phát hiện và cắt crop, sinh nhãn gợi ý, rà soát crop và nhãn văn bản trên giao diện web. Chỉ các mẫu đã rà soát mới được dùng để huấn luyện và đánh giá.

## 3.3. Phân bố dữ liệu

Hình 3 - 1 cho thấy phần lớn ảnh phát hiện có một hoặc hai biển số; trong tập kiểm tra, 70,8% ảnh có một biển và 18,2% có hai biển. Hình 3 - 2 cho thấy nhãn nhận dạng tập trung ở 8 và 9 ký tự (khoảng 94%); biển 6–7 ký tự chiếm khoảng 5% và biển 10 ký tự (xe máy điện) khoảng 1%.

::figure hinh/f32_so_bien_tren_anh.png | Hình 3 - 1. Tỷ lệ ảnh theo số biển số trên mỗi ảnh ở ba tập phát hiện | 13

::figure hinh/f33_do_dai_nhan.png | Hình 3 - 2. Phân bố độ dài nhãn văn bản ở ba tập nhận dạng | 13

## 3.4. Chia tập và kiểm soát rò rỉ dữ liệu

Tập nhận dạng được chia theo nhóm 80/10/10: các crop cùng nguồn (cùng ảnh gốc hoặc cùng phiên chụp) hoặc cùng chuỗi biển được đưa vào cùng một tập. Kiểm tra trên ba file nhãn cho thấy không có đường dẫn ảnh, chuỗi biển hay mã nguồn nào xuất hiện ở hai tập. Với bộ phát hiện, các ảnh cùng phiên chụp được đặt cùng tập.

Thư mục ảnh vật lý chưa được cập nhật theo lần chia nhóm; việc chia tập được quyết định bởi các file nhãn.

## 3.5. Tiền xử lý và tăng cường dữ liệu

::table Bảng 3 - 2. Tiền xử lý và tăng cường dữ liệu
| Mô hình | Đầu vào | Chuẩn hóa | Tăng cường |
|---|---|---|---|
| YOLOv8n scratch | 640×640, letterbox | mặc định Ultralytics | mosaic 1,0; HSV; co giãn; dịch; lật ngang |
| YOLOv8n COCO | 640×640, letterbox | mặc định Ultralytics | như trên |
| YOLOv11s COCO | 640×640, letterbox | mặc định Ultralytics | mosaic 0,8; mixup 0,15; xoay ±10°; HSV |
| CRNN baseline | 32×128, grayscale | chia 255 | augment mức light |
| VietOCR transfer | 32×128, RGB | theo VietOCR | augment mức light |
| PARSeq transfer | 32×128, RGB | (x − 0,5) / 0,5 | augment mức normal |

Bộ tăng cường cho nhận dạng gồm đệm viền, co giãn, dịch, xoay, phối cảnh, thu nhỏ–phóng to, đổi sáng/tương phản/gamma/HSV, mờ, nhiễu, nén JPEG và xóa vùng. Không dùng lật ảnh vì làm đổi thứ tự ký tự. Hình 3 - 3 minh họa crop huấn luyện.

Mức tăng cường được chọn khác nhau có chủ đích. Với phát hiện, YOLOv8n scratch và YOLOv8n COCO dùng cùng recipe mặc định để cô lập ảnh hưởng của pretrained; YOLOv11s dùng recipe mạnh hơn (mosaic 0,8; mixup 0,15; xoay ±10°; scale 0,5; HSV) vì mô hình lớn hơn và fine-tune với learning rate thấp. Với OCR, CRNN và VietOCR dùng mức `light`, PARSeq dùng `normal`: CRNN ưu tiên hội tụ ổn định trên dữ liệu nhỏ, VietOCR chỉ fine-tune 36 epoch từ pretrained nên tránh làm lệch đặc trưng đã học, còn ViT của PARSeq có sức chứa lớn hơn và huấn luyện bằng hoán vị nên chịu được biến đổi mạnh hơn. Vì mỗi mô hình dùng một recipe riêng, kết quả phản ánh **kiến trúc + recipe huấn luyện**, không phải ablation kiến trúc thuần; muốn tách riêng ảnh hưởng kiến trúc cần chạy lại với cùng một mức tăng cường.

::figure hinh/f31_vidu_crop.png | Hình 3 - 3. Ví dụ crop biển số trong tập huấn luyện và nhãn tương ứng (seed 42) | 14

# 4. CHIẾN LƯỢC VÀ TRIỂN KHAI 6 MÔ HÌNH

## 4.1. Chiến lược baseline và transfer learning

::table Bảng 4 - 1. Tổ chức 6 mô hình theo hai hướng
| Vai trò | Phát hiện biển số | Nhận dạng ký tự |
|---|---|---|
| Baseline from-scratch | YOLOv8n scratch (3,16M) | CRNN baseline, CNN tự build (10,03M) |
| Transfer 1 | YOLOv8n COCO (3,14M) | VietOCR, pretrained tiếng Việt (37,5M) |
| Transfer 2 | YOLOv11s COCO (9,43M) | PARSeq, pretrained scene text (23,8M) |

Với phát hiện, YOLOv8n scratch và YOLOv8n COCO dùng cùng kiến trúc, cùng dữ liệu và cùng lịch huấn luyện, chỉ khác khởi tạo; nhờ đó đo được ảnh hưởng của pretrained. YOLOv11s COCO là mô hình lớn hơn, đại diện cho hướng tăng năng lực. Với nhận dạng, CRNN baseline là mô hình nhỏ huấn luyện từ đầu; VietOCR và PARSeq là hai mô hình lớn hơn có pretrained. Việc huấn luyện VietOCR/PARSeq từ đầu không nằm trong phạm vi do kích thước mô hình và lượng dữ liệu.

## 4.2. Mô hình phát hiện biển số

::table Bảng 4 - 2. Cấu hình ba mô hình phát hiện
| Thông số | YOLOv8n scratch | YOLOv8n COCO | YOLOv11s COCO |
|---|---|---|---|
| Khởi tạo | random (YAML) | COCO | COCO |
| Số tham số | 3,16M | 3,14M | 9,43M |
| Epoch / batch | 40 / 8 | 40 / 8 | 40 / 8 |
| Kích thước đầu vào | 640 | 640 | 640 |
| Workers | 2 | 2 | 2 |
| Early stopping | patience 10 | patience 10 | patience 10 |
| Tăng cường | mặc định | mặc định | mạnh |
| Thời gian huấn luyện | 2 giờ 26 phút | 2 giờ 25 phút | 2 giờ 42 phút |

Cả ba detector dùng 2 workers để nạp và tăng cường dữ liệu song song. Trên Windows, workers quá cao có thể gây lỗi bộ nhớ chia sẻ; mức 2 là lựa chọn cân bằng giữa tốc độ và độ ổn định.

## 4.3. Mô hình nhận dạng ký tự

::table Bảng 4 - 3. Cấu hình ba mô hình nhận dạng
| Thông số | CRNN baseline | VietOCR 60 epoch | PARSeq 60 epoch |
|---|---|---|---|
| Kiến trúc | CNN tự build, BiLSTM, CTC | VGG19-BN, Transformer encoder–decoder | ViT encoder, Transformer decoder |
| Khởi tạo | random | pretrained tiếng Việt | pretrained scene text |
| Số tham số | 10,03M | 37,5M | 23,8M |
| Đầu vào | 32×128, grayscale | 32×128, RGB | 32×128, RGB |
| Mất mát | CTC | cross-entropy | cross-entropy |
| Giải mã | greedy | chọn bố cục theo confidence | tự hồi quy |
| Epoch / batch | 120 / 32 | 60 / 24 | 60 / 16 |
| Workers | 4 | 4 | 4 |
| Thời gian huấn luyện | 39,7 phút | 47,9 phút | 71,4 phút |

## 4.4. Pipeline end-to-end

Hình 4 - 1 mô tả luồng xử lý: ảnh → detector → lọc box → crop → OCR → ghép/sửa ký tự → chuẩn hóa định dạng. Pipeline 6 mô hình dùng chung cho đánh giá và đo tốc độ; demo bật thêm bộ lọc chất lượng crop và bộ phân xử ngữ cảnh xe.

::figure hinh/f41_pipeline.png | Hình 4 - 1. Sơ đồ pipeline của hệ thống 6 mô hình | 11

Một số chi tiết: hộp trùng lặp (IoU > 0,5) bị loại, hộp nhỏ bị bỏ; crop được đệm 2% kích thước hộp. OCR chạy hướng 0° trước; nếu kết quả hợp lệ và confidence ≥ 0,88 thì dừng, ngược lại thử các hướng còn lại. Các tham số chính ở Bảng 4 - 4.

Trong demo API, với biển 8 ký tự 4/4 nhập nhằng giữa ô tô cũ và xe máy cũ, hệ thống bật thêm bộ phân xử phụ dùng YOLOv8n COCO để xác định ô tô/xe máy quanh biển. Thành phần này chỉ dùng cho demo, không thuộc 6 mô hình so sánh và không dùng trong đánh giá/benchmark.

Demo cũng bật bộ lọc chất lượng crop: nếu crop giống biển bị cắt/nửa biển, hệ thống giữ nguyên hộp và ảnh crop nhưng bỏ qua OCR, để trường biển số rỗng. Bộ lọc này chỉ dùng cho demo, không dùng trong đánh giá/benchmark.

::table Bảng 4 - 4. Tham số pipeline
| Tham số | Giá trị | Ý nghĩa |
|---|---|---|
| Ngưỡng tin cậy phát hiện | 0,25 | ngưỡng detector khi suy luận |
| Khử trùng lặp | IoU > 0,5 | giữ hộp tin cậy cao hơn |
| Đệm crop | 2% | mở rộng mỗi cạnh |
| OCR_ORIENTATION | bật | deskew và thử 0°/90°/180°/270° |
| OCR_FAST_CONF | 0,88 | ngưỡng dừng sớm ở hướng 0° |
| OCR_QUALITY_THRESHOLD | 0,9 | ngưỡng lọc crop bị cắt/nửa biển (chỉ demo) |

## 4.5. Môi trường thực nghiệm

::table Bảng 4 - 5. Môi trường thực nghiệm
| Thành phần | Thông tin |
|---|---|
| GPU | NVIDIA GeForce RTX 3060 Laptop, 6 GB VRAM |
| Hệ điều hành | Windows |
| Thư viện | Python 3.13; PyTorch 2.6 + CUDA 12.4; Ultralytics ≥ 8.3; vietocr; PyTorch Lightning; timm; OpenCV |
| Backend / frontend | FastAPI, SQLite / React, Vite, Tailwind CSS |
| Seed | 42 |

## 4.6. Ứng dụng demo

Backend FastAPI cung cấp `/api/models`, `/api/predict`, `/api/batch`, `/api/compare`, `/api/history`. Frontend React gồm trang Test (chọn detector/OCR, xem hộp, chuỗi, confidence, thời gian), So sánh (3×3 tổ hợp) và Lịch sử (xem lại, xuất CSV). Hình 4 - 2 là kết quả chạy thử với YOLOv11s và PARSeq.

::figure hinh/f42_demo.jpg | Hình 4 - 2. Kết quả chạy thử demo với YOLOv11s và PARSeq | 11

# 5. THỰC NGHIỆM VÀ KẾT QUẢ

Kết quả dưới đây được đo trên tập kiểm tra sau khi huấn luyện đủ 6 mô hình. Toàn bộ quá trình đánh giá detection, OCR và benchmark hoàn tất trong khoảng 20 phút trên cùng một GPU.

## 5.1. Thiết lập đánh giá

- Phát hiện: 401 ảnh, 591 biển; mAP@0,5, mAP@0,75, mAP@0,5:0,95 (nội suy 11 điểm), Precision/Recall tại confidence 0,25.
- Nhận dạng: 525 crop; accuracy khớp hoàn toàn và CER, trước và sau hậu xử lý.
- Cùng một tập kiểm tra, cùng hàm đánh giá cho cả 3 mô hình mỗi bài toán.

## 5.2. Kết quả phát hiện biển số

Hình 5 - 1 là đường cong mAP@0,5 và box loss trên validation trong quá trình huấn luyện; Hình 5 - 2 là Precision–Recall của ba detector sau huấn luyện.

::figure hinh/f51_detection_curves.png | Hình 5 - 1. Đường cong huấn luyện của ba mô hình phát hiện | 13

::figure hinh/f52_detection_pr.png | Hình 5 - 2. Đường cong Precision–Recall trên validation của ba mô hình phát hiện (Ultralytics) | 13

::table Bảng 5 - 1. Kết quả phát hiện trên tập kiểm tra (401 ảnh, 591 biển)
| Mô hình | mAP@0,5 | mAP@0,75 | mAP@0,5:0,95 | Precision | Recall | TP | FP | FN | ms/ảnh |
|---|---|---|---|---|---|---|---|---|---|
| YOLOv8n scratch | 0,903 | 0,812 | 0,695 | 0,879 | 0,931 | 550 | 76 | 41 | 64,3 |
| YOLOv8n COCO | 0,906 | 0,889 | 0,716 | 0,906 | 0,944 | 558 | 58 | 33 | 40,1 |
| YOLOv11s COCO | 0,907 | 0,800 | 0,654 | 0,889 | 0,961 | 568 | 71 | 23 | 53,7 |

::figure hinh/f53_detection_bars.png | Hình 5 - 3. So sánh các chỉ số phát hiện trên tập kiểm tra | 13

**Nhận xét:** Ba detector đều vượt mAP@0,5 = 0,90. YOLOv8n COCO hơn bản scratch 0,4 điểm mAP@0,5 nhưng hơn 2,1 điểm mAP@0,5:0,95; precision tăng 2,7 điểm, recall tăng 1,4 điểm, số FP giảm từ 76 xuống 58 và FN từ 41 xuống 33. Như vậy pretrained COCO cải thiện chủ yếu chất lượng hộp (localization) hơn là khả năng phát hiện thô. YOLOv11s có mAP@0,5 cao nhất (0,907) và recall cao nhất (0,961; bỏ sót 23/591), nhưng mAP@0,75 và mAP@0,5:0,95 thấp hơn YOLOv8n COCO (0,800 và 0,654 so với 0,889 và 0,716), nghĩa là hộp kém khít hơn. Không mô hình nào thắng mọi chỉ số: YOLOv8n COCO cân bằng nhất về localization và precision, còn YOLOv11s phù hợp khi ưu tiên recall. Điểm test thấp hơn validation (ví dụ YOLOv11s 0,9617 xuống 0,9069 mAP@0,5) do khác cách tính giữa Ultralytics và hàm đánh giá VOC 11 điểm, cùng khác biệt điều kiện test.

## 5.3. Kết quả nhận dạng ký tự

Hình 5 - 4 là đường cong accuracy và CER trên validation trong quá trình huấn luyện; Bảng 5 - 2 và Hình 5 - 5 là kết quả sau huấn luyện.

::figure hinh/f54_ocr_curves.png | Hình 5 - 4. Đường cong huấn luyện của ba mô hình nhận dạng (VietOCR/PARSeq 60 epoch) | 13

**Nhận xét Hình 5 - 4:** Hai mô hình transfer hội tụ nhanh và ổn định: PARSeq đạt khoảng 86% accuracy và 3% CER trên validation, VietOCR đạt khoảng 60% và 11%; CRNN huấn luyện từ đầu chỉ đạt khoảng 27% accuracy, CER còn trên 20%. Khoảng cách này cho thấy pretrained và kiến trúc lớn tạo lợi thế rõ rệt cho bài toán chuỗi ký tự; đường cong VietOCR có dao động nhẹ nhưng xu hướng chung vẫn tăng.

::table Bảng 5 - 2. Kết quả nhận dạng trên tập kiểm tra (525 crop)
| Mô hình | Accuracy | CER | Accuracy sau hậu xử lý | CER sau hậu xử lý |
|---|---|---|---|---|
| CRNN baseline | 31,24% | 21,09% | 29,90% | 19,77% |
| VietOCR 60 epoch | 68,57% | 11,00% | 67,43% | 10,51% |
| PARSeq 60 epoch | 86,48% | 3,13% | 85,33% | 3,29% |

Ghi chú: trong quá trình rà soát, 07 nhãn test đã được sửa theo ảnh gốc: `49E77294→30E77294`, `88H128945→88H128949`, `29X01699→29F03899`, `TH6366→TM6366`, `25AE36819→29AE36819`, `35B472730→34B172730`, `36L94741→36L92741`. Các số trong bảng đã tính theo nhãn đúng.

::figure hinh/f55_ocr_bars.png | Hình 5 - 5. So sánh accuracy và CER của ba mô hình nhận dạng sau 60 epoch | 13

**Nhận xét Hình 5 - 5:** PARSeq cao nhất, hơn CRNN baseline 55,2 điểm accuracy và giảm CER từ 21,09% xuống 3,13%; VietOCR hơn baseline 37,3 điểm. Cả hai mô hình transfer đều dùng pretrained, nhưng PARSeq vượt VietOCR 17,9 điểm nhờ kiến trúc ViT/Transformer hoán vị và nguồn pretrained scene text phù hợp hơn. Hậu xử lý hiện làm giảm accuracy của cả ba (CRNN −1,3; VietOCR −1,1; PARSeq −1,1 điểm) và không bù được số mẫu bị làm sai (riêng PARSeq không sửa được mẫu sai nào), nên kết quả chính nên lấy trước hậu xử lý; các luật sửa hình dạng/định dạng cần được rà soát trước khi dùng trong pipeline. Do cách chia nhóm, 521/525 crop test là chuỗi chưa xuất hiện trong train/val; 4 mẫu trùng chuỗi với train/val, nên đây vẫn là đánh giá gần như không rò rỉ.

## 5.4. Phân tích lỗi của PARSeq

Hình 5 - 6 thống kê độ chính xác theo bố cục biển; Hình 5 - 7 minh họa các mẫu đúng có confidence thấp và mẫu sai có confidence cao.

::figure hinh/f56_parseq_layout.png | Hình 5 - 6. Độ chính xác của PARSeq 60 epoch theo bố cục biển | 13

::figure hinh/f57_parseq_examples.png | Hình 5 - 7. Ví dụ dự đoán đúng/sai của PARSeq 60 epoch | 13

**Nhận xét Hình 5 - 6 và Hình 5 - 7:** Trên 525 crop, PARSeq đọc đúng 454 mẫu (86,48%) và sai 71. Hậu xử lý còn 448 mẫu đúng (85,33%): làm mất 6 mẫu đúng và không sửa được mẫu sai nào.

Theo bố cục biển: biển một dòng đạt 160/167 (95,8%); ô tô hai dòng 52/65 (80,0%); xe máy cũ 64/77 (83,1%); dạng cao 50/66 (75,8%); dải nhập nhằng giữa ô tô hai dòng và xe máy cũ 128/150 (85,3%). Hai nhóm thấp nhất là dạng cao và ô tô hai dòng, nơi hình dạng biển và việc tách dòng dễ sai.

Theo hướng ảnh: 509 mẫu ở 0°, 3 mẫu 90°, 8 mẫu 180° và 5 mẫu 270°. Độ tin cậy trung bình của mẫu đúng là 0,994, của mẫu sai là 0,923; tuy vậy nhiều lỗi vẫn có confidence gần 1,0 nên ngưỡng confidence chỉ phát hiện được một phần. Hình 5 - 7 cho thấy rõ điều này: các mẫu đúng trong hình có confidence 0,87–0,92, còn các mẫu sai đều 0,99–1,00.

Trong 71 lỗi, 66 lỗi thay thế ký tự với cùng độ dài và 5 lỗi làm lệch độ dài. Các cặp nhầm nhiều nhất là 8→9 (9), 9→8 (5), 3→2 (4), 6→0 (4), 5→6 (4), 0→8 (4), 9→6 (3), 8→0 (3), M→N (3), 0→N (3), N→0 (3), 3→0 (3). Phần lớn là các cặp chữ số có hình dạng gần nhau.

Hậu xử lý làm sai 6 mẫu đã đúng, chủ yếu ở nhóm 9 ký tự có hình dạng hai dòng hoặc dải nhập nhằng. Ví dụ, 89E141591 thành 89E-415.91 và 29B224445 thành 29B-244.45. Nguyên nhân là bước sửa mâu thuẫn hình dạng xóa một ký tự để đưa chuỗi về định dạng ô tô; bước này cần được tắt hoặc chỉ áp dụng khi ký tự bị xóa có confidence rất thấp.

## 5.5. Thời gian xử lý end-to-end

Bảng 5 - 3 và Hình 5 - 8 là thời gian trung bình của 9 tổ hợp detector × OCR trên 10 ảnh kiểm tra.

::table Bảng 5 - 3. Thời gian xử lý trung bình end-to-end (ms/ảnh)
| Detector | CRNN baseline | VietOCR 60 epoch | PARSeq 60 epoch |
|---|---|---|---|
| YOLOv8n scratch | 142,1 | 1.626,5 | 333,0 |
| YOLOv8n COCO | 144,7 | 1.443,2 | 322,0 |
| YOLOv11s COCO | 161,0 | 2.040,8 | 411,2 |

::figure hinh/f58_benchmark.png | Hình 5 - 8. Thời gian xử lý trung bình của 9 tổ hợp | 13

**Nhận xét Hình 5 - 8:** CRNN nhanh nhất, VietOCR chậm nhất, PARSeq ở mức trung bình. Tổ hợp nhanh nhất là YOLOv8n scratch + CRNN (142,1 ms) nhưng CRNN chỉ đạt 31,24%. Trong các tổ hợp có độ chính xác cao, YOLOv8n COCO + PARSeq mất 322,0 ms và YOLOv11s + PARSeq mất 411,2 ms. Nếu ưu tiên recall, chọn YOLOv11s + PARSeq; nếu ưu tiên localization và tốc độ, chọn YOLOv8n COCO + PARSeq. VietOCR chậm 1,4–2,0 giây/ảnh vì phải thử cả bố cục một dòng và hai dòng. Các số đo trên 10 ảnh, sau warm-up, chưa tối ưu ONNX/TensorRT, nên chỉ dùng để so sánh tương đối.

## 5.6. Đường cong huấn luyện chi tiết

Các hình 5 - 9 đến 5 - 14 vẽ đường cong huấn luyện của từng mô hình. Với detector, loss là tổng box + cls + dfl; trục “accuracy” dùng **mAP trên validation** vì mAP là metric phù hợp hơn accuracy cho bài toán phát hiện. CRNN và VietOCR chỉ log train loss, val accuracy và val CER (không log val loss hoặc train accuracy); PARSeq có train/val loss và val accuracy/NED. Các hình dùng đúng các metric sẵn có, không suy diễn thêm.

::figure hinh/f59_learning_yolov8n_scratch.png | Hình 5 - 9. Đường cong huấn luyện YOLOv8n scratch: tổng loss train/val và mAP trên validation | 15

**Nhận xét Hình 5 - 9:** Loss giảm mạnh trong 10 epoch đầu rồi chững dần; mAP@0,5 tăng nhanh và đạt khoảng 0,90, còn mAP@0,5:0,95 khoảng 0,68–0,70. Val loss cao hơn train loss nhẹ ở cuối, cho thấy mô hình bắt đầu overfit nhưng mức độ chưa lớn.

::figure hinh/f60_learning_yolov8n_coco.png | Hình 5 - 10. Đường cong huấn luyện YOLOv8n COCO: tổng loss train/val và mAP trên validation | 15

**Nhận xét Hình 5 - 10:** Nhờ khởi tạo COCO, loss xuất phát thấp hơn bản scratch và giảm ổn định; mAP@0,5 đạt khoảng 0,91, mAP@0,5:0,95 khoảng 0,72. Đây là mô hình cân bằng nhất giữa chất lượng hộp và độ ổn định.

::figure hinh/f61_learning_yolov11s.png | Hình 5 - 11. Đường cong huấn luyện YOLOv11s COCO: tổng loss train/val và mAP trên validation | 15

**Nhận xét Hình 5 - 11:** Loss giảm nhanh nhưng dao động mạnh hơn hai mô hình YOLOv8n; mAP@0,5 vẫn đạt khoảng 0,91 trong khi mAP@0,5:0,95 chỉ khoảng 0,65. Kết quả này phù hợp với việc YOLOv11s có recall cao nhưng hộp kém khít hơn.

::figure hinh/f62_learning_crnn.png | Hình 5 - 12. Đường cong huấn luyện CRNN baseline: train loss, val accuracy và val CER | 15

**Nhận xét Hình 5 - 12:** Train loss giảm gần về 0 nhưng val accuracy chỉ bão hòa quanh 28% và CER còn khoảng 20%; khoảng cách train–validation lớn cho thấy CRNN từ đầu bị giới hạn bởi dữ liệu nhỏ và chưa học được biểu diễn tổng quát.

::figure hinh/f63_learning_vietocr.png | Hình 5 - 13. Đường cong huấn luyện VietOCR 60 epoch: train loss, val accuracy và val CER | 15

**Nhận xét Hình 5 - 13:** VietOCR hội tụ rõ sau khoảng 20–25 epoch; val accuracy đạt khoảng 60% và val CER khoảng 12,5%. Train loss tiếp tục giảm trong khi validation chững lại, nên checkpoint tốt nhất được chọn theo validation thay vì epoch cuối.

::figure hinh/f64_learning_parseq.png | Hình 5 - 14. Đường cong huấn luyện PARSeq 60 epoch: train/val loss, val accuracy và val CER | 15

**Nhận xét Hình 5 - 14:** PARSeq hội tụ nhanh nhất: val accuracy đạt khoảng 86% và CER khoảng 3–4% sau khoảng 15–20 epoch. Train loss tiếp tục giảm nhẹ trong khi val loss gần như đi ngang, dấu hiệu overfit nhẹ; checkpoint tốt nhất là epoch 51 theo validation.

## 5.7. Ma trận nhầm lẫn ký tự

Ba ma trận nhầm lẫn ký tự được dựng cho PARSeq, VietOCR và CRNN từ các mẫu đọc sai nhưng có cùng độ dài với nhãn (lần lượt 66/71, 131/165 và 311/361 mẫu). Các mẫu lệch độ dài được thống kê riêng vì cần căn chuỗi. Mỗi ô là số lần một ký tự đích bị thay bằng ký tự dự đoán tại cùng vị trí; đường chéo đúng đã bỏ. Bảng 5 - 4 tóm tắt số lỗi, còn Hình 5 - 15 đến 5 - 17 là ma trận của từng mô hình.

::table Bảng 5 - 4. Thống kê lỗi ký tự của ba mô hình nhận dạng
| Mô hình | Mẫu sai | Cùng độ dài | Lệch độ dài | Lỗi thay thế | Chữ số → chữ số | Cặp nhầm nhiều nhất |
|---|---:|---:|---:|---:|---:|---|
| PARSeq 60 epoch | 71 | 66 | 5 | 119 | 87 (73,1%) | 8→9 (9) |
| VietOCR 60 epoch | 165 | 131 | 34 | 328 | 264 (80,5%) | 5→3 (14) |
| CRNN baseline | 361 | 311 | 50 | 714 | 565 (79,1%) | 8→0 (24) |

Số lỗi thay thế giảm mạnh từ CRNN (714) xuống VietOCR (328) và PARSeq (119); tỉ lệ mẫu lệch độ dài cao nhất ở VietOCR (20,6%), thấp nhất ở PARSeq (7,0%).

::figure hinh/f65_char_confusion_parseq.png | Hình 5 - 15. Ma trận nhầm lẫn ký tự của PARSeq 60 epoch (66 mẫu sai cùng độ dài) | 13

**Nhận xét Hình 5 - 15:** Lỗi tập trung ở chữ số: 87/119 lỗi thay thế (73,1%) là chữ số → chữ số, 16 lỗi chữ → chữ (13,4%), 9 lỗi chữ số → chữ và 7 lỗi chữ → chữ số. Cặp 8→9 nhiều nhất (9 lần), tiếp theo là 9→8 và 0→8 (5 lần mỗi cặp); tính cả hai chiều, 8↔9 có 14 lỗi (11,8% tổng số lỗi thay thế) và 8 là ký tự đích sai nhiều nhất (19/318 lần xuất hiện, 6,0%). Các nhóm còn lại là 0↔8 (7 lỗi), 5↔6 (5), 6↔0 (5), 3→2 (4), 3→0 (3), đều là các cặp chữ số có nét cong hoặc nét khép kín gần nhau. Với chữ cái, M→N là 3 lần (14,3% số lần xuất hiện của M), N→0 và 0→N mỗi cặp 3 lần (N→0 chiếm 15,0% số lần N), T→Y 2 lần (18,2% số lần T). Các tỉ lệ của chữ cái dựa trên ít mẫu (T: 11, N: 20, M: 21, Y: 5) nên chỉ nên đọc như dấu hiệu định tính, không phải ước lượng chắc chắn.

::figure hinh/f66_char_confusion_vietocr.png | Hình 5 - 16. Ma trận nhầm lẫn ký tự của VietOCR 60 epoch (131 mẫu sai cùng độ dài) | 13

**Nhận xét Hình 5 - 16:** VietOCR có 328 lỗi thay thế, gấp 2,8 lần PARSeq. Chữ số → chữ số chiếm 264/328 (80,5%); chữ → chữ 54 (16,5%), chữ số → chữ 7 (2,1%) và chữ → chữ số 3 (0,9%). Khác PARSeq, cặp nhầm nhiều nhất là 5→3 (14 lần), tiếp theo 7→1 (12), 6→0 (10), 5→6 và 2→3 (9 mỗi cặp), 9→8 và 3→0 (7 mỗi cặp). Ma trận lan rộng hơn: nhiều cặp chữ số đạt từ 5 lần trở lên (9→5, 8→0, 8→2, 2→7, 6→5, 3→2, 9→0), cho thấy VietOCR không chỉ nhầm 8/9 mà còn nhầm cả 5/3, 7/1 và 6/0. Ở nhóm chữ, F→E (4 lần) và B→A, N→M, L→A (3 lần mỗi cặp) là các nhầm lẫn đáng chú ý. Tỉ lệ mẫu lệch độ dài của VietOCR là 34/165 (20,6%), cao nhất trong ba mô hình, nên lỗi tách/ghép chuỗi và hướng ảnh cần được xử lý riêng.

::figure hinh/f67_char_confusion_crnn.png | Hình 5 - 17. Ma trận nhầm lẫn ký tự của CRNN baseline (311 mẫu sai cùng độ dài) | 13

**Nhận xét Hình 5 - 17:** CRNN có 714 lỗi thay thế, gấp 6 lần PARSeq và 2,2 lần VietOCR. Chữ số → chữ số chiếm 565/714 (79,1%), chữ → chữ 145 (20,3%), còn chữ số ↔ chữ chỉ 4 lỗi (0,6%). Điều này cho thấy CRNN phân biệt được lớp ký tự (số với chữ) nhưng phân biệt rất kém trong cùng lớp. Các cặp nhầm nhiều nhất là 8→0 (24), 6→8 (22), 7→1 (21), 9→8 và 8→9 (17 mỗi cặp), 3→9 (15), 4→2 (13), 8→6, 4→1 và 5→3 (12 mỗi cặp); ma trận gần như phủ kín các cặp chữ số. Với chữ cái, F→E và B→H (8 mỗi cặp), M→H (6), B→A, B→E, H→B, M→N và G→E (4 mỗi cặp) là các nhóm nổi bật. CRNN cũng có 50/361 mẫu lệch độ dài (13,9%), thấp hơn tỉ lệ của VietOCR nhưng cao hơn PARSeq về số tuyệt đối.

**So sánh:** Khi mô hình yếu đi, lỗi không chỉ tăng mà còn phân tán. PARSeq có 119 lỗi thay thế, cặp lớn nhất chiếm 7,6% tổng lỗi; VietOCR có 328 lỗi, cặp lớn nhất 4,3%; CRNN có 714 lỗi, cặp lớn nhất 3,4%. Số ký tự đích có lỗi cũng tăng từ 20 (PARSeq) lên 26 (VietOCR) và 30 (CRNN). Điều này phù hợp với accuracy 86,48% → 68,57% → 31,24%: PARSeq sai ít và tập trung vào 8/9, còn CRNN sai nhiều kiểu, trải rộng khắp bảng. Chữ số vẫn là nguồn lỗi chính ở cả ba mô hình (73–81%), trong đó CRNN có tỉ lệ chữ → chữ cao nhất (20,3%).

**Lỗi độ dài và hướng ảnh:** Tỉ lệ mẫu lệch độ dài là 5/71 (7,0%) ở PARSeq, 34/165 (20,6%) ở VietOCR và 50/361 (13,9%) ở CRNN. Nhiều mẫu trong nhóm này có orientation 90°, 180° hoặc 270°, và một số trường hợp cho thấy lỗi tách/ghép dòng; ví dụ CRNN dự đoán 80A06538 (xoay 90°) thành 29AF03350, còn PARSeq dự đoán 17MĐ210931 (xoay 180°) thành 30K445604. Vì vậy ma trận thay thế chưa phản ánh hết lỗi: ngoài nhầm ký tự, cả ba mô hình còn sai việc tách/ghép chuỗi và xử lý hướng biển.

**Hàm ý:** Cả ba ma trận đều cho thấy chữ số là nguồn lỗi chính, nên cần ưu tiên dữ liệu và hard-negative cho các cặp 8/9, 0/8, 5/6, 3/2 (PARSeq) và mở rộng sang 5/3, 7/1, 6/8 (VietOCR, CRNN). Cần thêm ràng buộc định dạng/lexicon, kiểm tra hướng biển và tách dòng trước khi đọc. Ngưỡng confidence không đủ để lọc các lỗi này vì, như mục 5.4, mẫu sai của PARSeq vẫn có confidence trung bình 0,923 và nhiều mẫu gần 1,00.

## 5.8. Thảo luận

**Ảnh hưởng của pretrained.** Với phát hiện, pretrained COCO chỉ cải thiện 0,4 điểm mAP@0,5 nhưng cải thiện 2,1 điểm mAP@0,5:0,95, 2,7 điểm precision và 1,4 điểm recall so với YOLOv8n scratch. Baseline đã đạt 0,903 mAP@0,5 nên dư địa của pretrained trên chỉ số dễ này không lớn; lợi ích rõ hơn ở chất lượng hộp. Với nhận dạng, transfer learning tạo khoảng cách lớn: VietOCR hơn baseline 37,3 điểm và PARSeq hơn baseline 55,2 điểm accuracy; CER giảm từ 21,09% xuống 11,00% và 3,13%. Đây là kết quả phù hợp với kỳ vọng: bài toán chuỗi ký tự khó hơn và mô hình nhỏ huấn luyện từ đầu bị giới hạn bởi dữ liệu.

**Đánh đổi kiến trúc, độ chính xác và tốc độ.** YOLOv11s có recall cao nhất nhưng mAP@0,5:0,95 thấp hơn YOLOv8n COCO; mô hình lớn hơn không tự động tốt hơn ở mọi tiêu chí. PARSeq vừa chính xác nhất vừa nhanh hơn VietOCR trong benchmark (322–411 ms so với 1,4–2,0 giây cho toàn pipeline), nhờ không phải thử hai bố cục. Hậu xử lý hiện là điểm yếu: nó làm giảm accuracy của cả ba mô hình OCR và làm mất 6 mẫu đúng của PARSeq, nên cần được sửa trước khi đưa vào sử dụng thực tế.

**Hạn chế của thực nghiệm.** Dữ liệu còn nhỏ và chưa đa dạng về thành phố, camera, thời điểm; baseline CRNN chỉ đạt 31,24% cho thấy huấn luyện từ đầu trên dữ liệu này còn khó. Chưa đánh giá end-to-end trên toàn bộ tập kiểm tra (tỷ lệ biển được phát hiện và đọc đúng hoàn toàn); benchmark chỉ dùng 10 ảnh và chưa tối ưu tốc độ.

# 6. KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN

## 6.1. Kết luận

Đề tài đã tổ chức hệ thống theo đúng chiến lược baseline và transfer learning: một mô hình nhỏ huấn luyện từ đầu và hai mô hình transfer cho mỗi bài toán. Trên tập kiểm tra, YOLOv8n COCO đạt mAP@0,5 = 0,906 và mAP@0,5:0,95 = 0,716; YOLOv11s đạt recall cao nhất 0,961. Với nhận dạng, PARSeq đạt 86,48% accuracy và CER 3,13%, cao hơn CRNN baseline 55,2 điểm và VietOCR 17,9 điểm. Tổ hợp YOLOv8n COCO + PARSeq xử lý khoảng 322 ms/ảnh, còn YOLOv11s + PARSeq khoảng 411 ms/ảnh trên GPU laptop.

Từ kết quả, chúng em rút ra bốn nhận xét: (i) transfer learning cải thiện rất rõ với bài toán nhận dạng chuỗi, còn với phát hiện mức cải thiện khiêm tốn vì baseline đã mạnh; (ii) kiến trúc và nguồn pretrained quan trọng: PARSeq vượt VietOCR dù cùng là mô hình transfer; (iii) hậu xử lý theo luật hiện làm giảm kết quả và cần được rà soát; (iv) cần đánh giá end-to-end và bổ sung dữ liệu để kết luận vững hơn.

## 6.2. Hạn chế

- Dữ liệu còn hạn chế về quy mô và độ đa dạng; biển xe máy điện và biển cũ 6–7 ký tự còn ít.
- CRNN baseline chỉ đạt 31,24%, cho thấy huấn luyện từ đầu trên dữ liệu nhỏ còn khó; cần thêm dữ liệu hoặc khởi tạo transfer cho baseline này.
- Hậu xử lý hiện làm giảm accuracy của cả ba mô hình OCR và làm mất 6 mẫu đúng của PARSeq; các luật sửa hình dạng/định dạng chưa được kiểm chứng đầy đủ.
- YOLOv11s có recall cao nhất nhưng mAP@0,5:0,95 thấp hơn YOLOv8n COCO; việc chọn detector phụ thuộc mục tiêu (bỏ sót hay hộp khít).
- Chưa đánh giá end-to-end trên toàn bộ tập kiểm tra.
- Hệ thống hoạt động theo tập đóng, chưa có cơ chế từ chối ảnh không chứa biển số.
- Với biển 8 ký tự 4/4 nhập nhằng, nếu tắt bộ phân xử phụ (ngữ cảnh xe), hai detector có thể cho hai loại biển khác nhau; demo bật bộ phân xử này, còn đánh giá 6 mô hình thì không.
- Với biển bị cắt/nửa biển, demo chỉ giữ crop và bỏ OCR (trường biển số rỗng), không khôi phục ký tự; bộ lọc chất lượng crop chỉ bật trong demo.
- Các mô hình dùng mức tăng cường khác nhau (YOLOv11s mạnh hơn YOLOv8n; PARSeq normal so với CRNN/VietOCR light), nên kết quả là so sánh recipe thực tế, chưa phải ablation kiến trúc thuần.
- Tốc độ chưa được tối ưu bằng ONNX/TensorRT; benchmark chỉ trên 10 ảnh.

## 6.3. Hướng phát triển

1) Sửa hậu xử lý: tắt hoặc thu hẹp bước sửa mâu thuẫn hình dạng, kiểm tra lại trên toàn bộ tập test; kỳ vọng khôi phục khoảng 6 mẫu đúng của PARSeq.
2) Bổ sung dữ liệu cho biển hiếm, điều kiện chụp khó; thử CRNN transfer (khởi tạo VGG từ VietOCR) để cải thiện baseline.
3) Đánh giá end-to-end (phát hiện + nhận dạng) trên toàn bộ tập kiểm tra.
4) Tối ưu tốc độ bằng ONNX/TensorRT và theo dõi video.
5) Thêm cơ chế từ chối dựa trên confidence.

::title TÀI LIỆU THAM KHẢO

[1] Bộ Công an, Thông tư 24/2023/TT-BCA về biển số xe. [Bổ sung tên đầy đủ và ngày ban hành.]

[2] J. Redmon, S. Divvala, R. Girshick, and A. Farhadi, "You only look once: Unified, real-time object detection," in *Proc. CVPR*, 2016, pp. 779–788.

[3] G. Jocher, A. Chaurasia, and J. Qiu, "Ultralytics YOLOv8," GitHub, 2023. https://github.com/ultralytics/ultralytics

[4] Ultralytics, "YOLO11," tài liệu kỹ thuật, 2024. https://docs.ultralytics.com

[5] T.-Y. Lin et al., "Microsoft COCO: Common objects in context," in *Proc. ECCV*, 2014, pp. 740–755.

[6] B. Shi, X. Bai, and C. Yao, "An end-to-end trainable neural network for image-based sequence recognition and its application to scene text recognition," *IEEE TPAMI*, vol. 39, no. 11, pp. 2298–2304, 2017.

[7] A. Graves, S. Fernández, F. Gomez, and J. Schmidhuber, "Connectionist temporal classification: Labelling unsegmented sequence data with recurrent neural networks," in *Proc. ICML*, 2006, pp. 369–376.

[8] K. Simonyan and A. Zisserman, "Very deep convolutional networks for large-scale image recognition," in *Proc. ICLR*, 2015.

[9] S. Ioffe and C. Szegedy, "Batch normalization: Accelerating deep network training by reducing internal covariate shift," in *Proc. ICML*, 2015, pp. 448–456.

[10] pbcquoc, "vietocr: Transformer-based Vietnamese text recognition," GitHub. https://github.com/pbcquoc/vietocr

[11] A. Vaswani et al., "Attention is all you need," in *Proc. NeurIPS*, 2017, pp. 5998–6008.

[12] D. Bautista and R. Atienza, "Scene text recognition with permuted autoregressive sequence models," in *Proc. ECCV*, 2022, pp. 178–196. https://github.com/baudm/parseq

[13] A. Dosovitskiy et al., "An image is worth 16×16 words: Transformers for image recognition at scale," in *Proc. ICLR*, 2021.

[14] I. Loshchilov and F. Hutter, "Decoupled weight decay regularization," in *Proc. ICLR*, 2019.

[15] L. N. Smith and N. Topin, "Super-convergence: Very fast training of neural networks using large learning rates," in *Proc. SPIE*, 2019.

[16] P. Micikevicius et al., "Mixed precision training," in *Proc. ICLR*, 2018.

[17] M. Everingham et al., "The PASCAL visual object classes (VOC) challenge," *IJCV*, vol. 88, no. 2, pp. 303–338, 2010.

::title PHÂN CÔNG CÔNG VIỆC

::table
| Thành viên | Nhiệm vụ chính |
|---|---|
| [Họ và tên 1] | Thu thập và gán nhãn dữ liệu |
| [Họ và tên 2] | Huấn luyện và đánh giá mô hình phát hiện |
| [Họ và tên 3] | Huấn luyện và đánh giá mô hình nhận dạng |
| [Họ và tên 4] | Pipeline, API và giao diện demo |
| [Họ và tên 5] | Tổng hợp kết quả và viết báo cáo |

Cần cập nhật theo phân công thực tế.

::title PHỤ LỤC A. HƯỚNG DẪN CHẠY

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Huấn luyện 6 mô hình:

```
python training/train_detection.py --model yolov8n_scratch
python training/train_detection.py --model yolov8n
python training/train_detection.py --model yolov11s
python training/train_ocr_crnn.py --config configs/ocr/crnn_baseline.yaml
python training/train_ocr_vietocr.py
python training/train_ocr_parseq.py
```

Đánh giá và benchmark:

```
python -m src.evaluate.eval_detection
python -m src.evaluate.eval_ocr
python -m src.evaluate.benchmark
```

Chạy demo:

```
uvicorn api.main:app --reload --port 8000
cd web
npm install
npm run dev
```

::title PHỤ LỤC B. CHECKPOINT CỦA 6 MÔ HÌNH

::table Bảng B - 1. Checkpoint sử dụng trong báo cáo
| Tệp | Mô hình | Vai trò |
|---|---|---|
| checkpoints/detection/yolov8n_scratch_best.pt | YOLOv8n scratch | baseline |
| checkpoints/detection/yolov8n_best.pt | YOLOv8n COCO | transfer 1 |
| checkpoints/detection/yolov11s_best.pt | YOLOv11s COCO | transfer 2 |
| checkpoints/ocr/crnn_baseline_best.pth | CRNN baseline | baseline |
| checkpoints/ocr/vietocr_clean_best.pth | VietOCR | transfer 1 |
| checkpoints/ocr/parseq_best.pth | PARSeq | transfer 2 |

Các checkpoint của mô hình cũ đã được lưu trữ ngoài phạm vi báo cáo.
