# Sơ đồ luồng chạy & Giải phẫu Toán học PaddleOCR (Theo thứ tự đọc)

Khác với VietOCR chỉ giải quyết duy nhất bài toán nhận dạng 1 dòng chữ đã cắt sẵn, **PaddleOCR** là một hệ thống thị giác máy tính đầu-cuối (End-to-End OCR Pipeline) xử lý trọn vẹn bức ảnh nguyên khổ (hóa đơn, CCCD, trang sách, biển hiệu ngoài trời...).

Khi chạy nhận dạng ảnh (`tools/infer/predict_system.py`), chương trình điều phối dữ liệu qua dây chuyền 3 trạm liên hoàn:  
**Luồng 1 (Tìm khung chữ — Detection) ➔ Luồng 2 (Kéo phẳng & Xoay hướng — Rectification & Direction) ➔ Luồng 3 (Đọc ký tự — Recognition)**.  
Khi cần tự dạy lại mô hình, chưng cất tri thức hoặc đóng gói triển khai (`tools/train.py`, `tools/export_model.py`), mới dùng tới **Luồng 4**.

---

## Phần I. Tóm tắt Tư duy Cốt lõi (Mental Model toàn hệ thống)

Nếu cần nắm trọn linh hồn thiết kế của PaddleOCR trước khi đọc từng file code hay công thức chi tiết, hãy ghi nhớ **5 nguyên lý tư duy kiến trúc** sau:

### 1. Tư duy tổng thể: "Chia để trị theo không gian 2D ➔ 1D"
Một bức ảnh chụp thực tế chứa hàng chục dòng chữ nằm nghiêng ngả, cỡ chữ to nhỏ khác nhau và có thể bị lộn ngược $180^\circ$. Thay vì bắt một mạng nơ-ron khổng lồ vừa dò vị trí vừa đọc chữ cùng lúc (rất nặng và dễ sai), PaddleOCR tách làm 3 chuyên gia độc lập:
- **Chuyên gia 1 — `TextDetector` (Luồng 1):** Chỉ nhìn hình khối 2D để khoanh vùng tọa độ đa giác 4 góc của từng dòng chữ, không quan tâm chữ đó viết gì.
- **Bộ chuyển đổi & Chuyên gia 2 — `get_rotate_crop_image` + `TextClassifier` (Luồng 2):** Kéo căng từng tứ giác nghiêng về băng giấy chữ nhật nằm ngang phẳng phiu, sau đó kiểm tra nhanh xem băng giấy có bị lộn ngược đầu $180^\circ$ không để lật lại cho thuận mắt.
- **Chuyên gia 3 — `TextRecognizer` (Luồng 3):** Ép chiều cao băng giấy về cố định `48px`, nén trục dọc thành chuỗi đặc trưng 1D từ trái sang phải rồi dịch ra văn bản.

### 2. Tư duy Luồng 1 (Detection — DBNet): "Tô bản đồ nhiệt + Ép gầy lúc học, bơm phồng lúc chạy + Ngưỡng mềm khả vi"
- **Tại sao không vẽ hộp chữ nhật như YOLO?** Chữ nghiêng mà vẽ hộp chữ nhật thẳng đứng thì hộp của dòng trên sẽ đè cắt vào chữ của dòng dưới. DBNet chuyển sang **phân đoạn từng điểm ảnh (Pixel Segmentation)**: chấm điểm từng pixel xem chỗ nào có chữ, tạo ra một **bản đồ nhiệt xác suất $P$**.
- **Mẹo chống dính dòng:** Hai dòng chữ in sát nhau rất dễ bị tô màu lem dính làm một khối. Lúc huấn luyện, thuật toán hình học đa giác Vatti Clipping cố tình **thu nhỏ khung nhãn gốc vào trong** để ép mạng chỉ dự đoán phần **lõi xương sống** của dòng chữ (tạo khe hở an toàn giữa các dòng). Lúc chạy thật, sau khi tách được từng "đảo lõi" riêng biệt, thuật toán mới **bơm phồng đa giác ngược ra ngoài** để ôm trọn nét chữ và dấu thanh tiếng Việt.
- **Mẹo cắt ngưỡng học được:** Phép so sánh cứng `P > ngưỡng` không có đạo hàm nên mạng không tự sửa sai được. DBNet thay bằng hàm Sigmoid dốc đứng ($k=50$) kết hợp **bản đồ ngưỡng động $T$** tự thích nghi với vùng sáng/tối của ảnh.

### 3. Tư duy Luồng 2 (Rectification & Direction): "Nắn thẳng không gian & Trạm gác nhị phân siêu nhẹ"
- Mạng đọc chữ ở Luồng 3 chỉ đọc tốt các dòng chữ nằm ngang từ trái sang phải; nếu đưa chữ nghiêng chéo hoặc lộn ngược $180^\circ$ vào, nó sẽ đọc ra chuỗi vô nghĩa.
- Luồng 2 dùng **biến đổi phối cảnh 4 điểm (Homography)** để nắn thẳng dòng chữ, sau đó dùng một mạng CNN siêu nhỏ (`PPLCNet`) phân loại nhị phân 2 lớp ($0^\circ$ và $180^\circ$), chỉ can thiệp lật ảnh khi độ tự tin vượt ngưỡng khắt khe (`0.9`) để tránh xoay nhầm các chữ ngắn đối xứng (như `"NO"`, `"SOS"`, `"080"`).

### 4. Tư duy Luồng 3 (Recognition — SVTR & CTC): "Nhìn toàn cục không cần RNN + Quy hoạch động căn chỉnh tự do"
- **Thay thế RNN bằng SVTR:** Thay vì dùng mạng hồi quy BiLSTM chạy tuần tự từng cột pixel từ trái sang phải (chậm trên GPU), kiến trúc **SVTR** cắt dòng chữ thành các mảnh nhỏ (patches) và dùng cơ chế **Local Mixing** (nhìn nét chữ cục bộ) xen kẽ **Global Mixing** (nhìn ngữ cảnh cả câu) để xử lý song song 100%.
- **Giải mã CTC không cần Decoder tự hồi quy:** Khác với VietOCR phải sinh từng chữ một qua Decoder, đầu ra của PaddleOCR dự đoán thẳng xác suất ký tự tại mọi lát cắt ngang $t = 1 \dots T$, sau đó dùng ký tự rỗng `<blank>` ($\epsilon$) làm vách ngăn để gộp các chữ trùng lặp và giải mã tức thì.

### 5. Tư duy Luồng 4 (Training & Distillation): "Dạy đa nhiệm (GTC) & Chưng cất thầy-trò (CML)"
- **GTC (Guided Training of CTC):** Nhánh CTC chạy siêu nhanh nhưng yếu về ngữ cảnh; nhánh Attention (như VietOCR) học ngữ cảnh rất giỏi nhưng chạy chậm. Lúc huấn luyện, PaddleOCR gắn song song cả hai đầu ra: dùng nhánh Attention làm "gia sư" uốn nắn đặc trưng của Backbone, đến khi chạy thật thì **cắt bỏ hoàn toàn nhánh Attention**, chỉ giữ lại nhánh CTC nhẹ và nhanh.
- **CML (Collaborative Mutual Learning):** Cho nhiều mô hình (Thầy lớn + nhiều Trò nhỏ) cùng học trên một batch dữ liệu và bắt chước phân phối xác suất đầu ra lẫn nhau qua hàm KL-Divergence.

---

## Phần II. Sơ đồ luồng chạy & Giải phẫu Code từng bước (4 Luồng)

### 1. Luồng 1: Phát hiện vùng chữ — Text Detection (`predict_det.py` ➔ `det_db_head.py` ➔ `db_postprocess.py`)

- **Input:** Ảnh nguyên trang (`.jpg`, `.png`,...) shape `(H, W, 3)` + file cấu hình `.yml`.
- **Output:** Danh sách tọa độ đa giác 4 góc `dt_boxes` shape `(N, 4, 2)` bao quanh từng dòng chữ.

```mermaid
flowchart TD
    D1["Ảnh nguyên trang (H, W, 3)"] --> D2["Resize cạnh theo bội số của 32 & Chuẩn hóa ImageNet\nShape: (1, 3, H_new, W_new)"]
    D2 --> D3["Backbone (PPLCNetV3 / ResNet) + Neck (RSEFPN)\nRút trích đặc trưng đa tỷ lệ 1/4, 1/8, 1/16, 1/32"]
    D3 --> D4["DBHead (det_db_head.py)\nSinh bản đồ xác suất P, ngưỡng động T, nhị phân B_hat"]
    D4 --> D5["Hậu xử lý (db_postprocess.py)\nTìm contour, chấm điểm & Nới biên đa giác (Unclip)"]
    D5 --> D6["Sắp xếp thứ tự khung chữ từ trên xuống dưới, trái sang phải\nOutput: dt_boxes (N, 4, 2)"]
```

#### Giải phẫu chi tiết từng file trong Luồng 1:
1. **`tools/infer/predict_det.py` (`TextDetector`):**
   - Đọc ảnh bằng `cv2.imread()` (định dạng `HWC`, hệ màu `BGR`).
   - Gọi `DetResizeForTest` co giãn ảnh sao cho cạnh dài nhất không vượt quá `limit_side_len` (mặc định `960px`) và cả hai cạnh đều là **bội số của `32`**.
   - Chuẩn hóa pixel theo thống kê ImageNet, chuyển trục sang `(1, 3, H_new, W_new)` và đẩy qua mạng dự đoán.
2. **`ppocr/modeling/necks/rnn.py` / `db_fpn.py` (`RSEFPN` — Residual Squeeze-and-Excitation FPN):**
   - Nhận 4 bản đồ đặc trưng từ Backbone ở các độ phân giải giảm dần ($1/4, 1/8, 1/16, 1/32$).
   - Phóng to (upsample) các tầng sâu từ dưới lên trên, cộng gộp với các tầng nông để vừa giữ được **ngữ nghĩa khối chữ lớn**, vừa bảo toàn **chi tiết nét chữ nhỏ**, sau đó nối ghép (concat) thành một tensor chung ở tỷ lệ $1/4$ kích thước ảnh.
3. **`ppocr/modeling/heads/det_db_head.py` (`DBHead`):**
   - Chia làm 2 nhánh tích chập chuyển vị (`ConvTranspose2d`) phóng to ngược từ $1/4$ về lại đúng kích thước gốc `(1, 1, H_new, W_new)`:
     - Nhánh 1 sinh **Bản đồ xác suất $P$** (Probability Map).
     - Nhánh 2 sinh **Bản đồ ngưỡng thích nghi $T$** (Threshold Map).
   - Khi huấn luyện, kết hợp $P$ và $T$ qua công thức nhị phân hóa khả vi để sinh thêm **Bản đồ nhị phân xấp xỉ $\hat{B}$**.
4. **`ppocr/postprocess/db_postprocess.py` (`DBPostProcess`):**
   - Lấy bản đồ xác suất $P$, cắt ngưỡng thô `P > thresh` (mặc định `0.3`) tạo ảnh nhị phân.
   - Dùng `cv2.findContours` tách từng cụm điểm trắng rời rạc thành các đa giác.
   - Tính điểm tự tin trung bình bên trong đa giác (`box_score_fast`), loại bỏ các đốm nhiễu có điểm thấp hơn `box_thresh` (mặc định `0.6`).
   - Dùng thư viện `pyclipper` (thuật toán Vatti Clipping) **bơm phồng (unclip)** đa giác ra ngoài một khoảng $D'$ và ép thành tứ giác 4 góc tối thiểu (`cv2.minAreaRect`).

---

### 2. Luồng 2: Kéo phẳng & Phân loại hướng chữ (`predict_system.py` ➔ `predict_cls.py`)

- **Input:** Ảnh gốc `(H, W, 3)` + danh sách tọa độ 4 góc `dt_boxes` từ Luồng 1.
- **Output:** Danh sách `N` mảnh ảnh dòng chữ đã nắn thẳng ngang và xoay đúng chiều đọc $0^\circ$.

```mermaid
flowchart TD
    R1["Ảnh gốc (H, W, 3) + Tọa độ 4 đỉnh tứ giác dt_boxes"] --> R2["Biến đổi phối cảnh 4 điểm (get_rotate_crop_image)\nKéo tứ giác nghiêng thành hình chữ nhật phẳng"]
    R2 --> R3{"Tỷ lệ H_crop / W_crop >= 1.5?\n(Chữ viết dọc)"}
    R3 -- Có --> R4["Xoay ngang ảnh 90° ngược chiều kim đồng hồ"]
    R3 -- Không --> R5["Giữ nguyên hướng ngang"]
    R4 --> R6["Resize & Đệm viền đen về (N, 3, 48, 192)\nChuẩn hóa về [-1, 1]"]
    R5 --> R6
    R6 --> R7["Mạng phân loại hướng (PPLCNet / MobileNetV3)\nTính xác suất 2 lớp: [0°, 180°]"]
    R7 --> R8{"Lớp = 180° và prob > 0.9?"}
    R8 -- Có --> R9["Lật ngược ảnh 180° (cv2.rotate)"]
    R8 -- Không --> R10["Giữ nguyên mảnh ảnh dòng chữ chuẩn"]
```

#### Giải phẫu chi tiết từng bước trong Luồng 2:
1. **`get_rotate_crop_image` (trong `tools/infer/utility.py`):**
   - Nhận 4 đỉnh $(p_0, p_1, p_2, p_3)$ của một đa giác nghiêng, tính chiều rộng chuẩn $W_{\text{crop}}$ và chiều cao chuẩn $H_{\text{crop}}$.
   - Tính ma trận biến đổi phối cảnh $3 \times 3$ (`cv2.getPerspectiveTransform`) và ánh xạ vùng ảnh nghiêng về khung chữ nhật phẳng (`cv2.warpPerspective`).
   - Nếu dòng chữ viết theo chiều dọc ($H_{\text{crop}} / W_{\text{crop}} \ge 1.5$), tự động xoay $90^\circ$ để chuyển thành dòng chữ ngang.
2. **`tools/infer/predict_cls.py` (`TextClassifier`):**
   - Gom các mảnh ảnh thành từng mini-batch (mặc định `cls_batch_num = 6`), resize chiều cao về `48px`, chiều rộng tối đa `192px` (phần thiếu bên phải đệm giá trị `0`).
   - Đưa qua mạng `PPLCNet` xuất ra xác suất 2 lớp `(p_0, p_180)`. Nếu `p_180 > 0.9`, lật ngược ma trận ảnh lại $180^\circ$.

---

### 3. Luồng 3: Nhận dạng ký tự — Text Recognition (`predict_rec.py` ➔ `rec_svtrnet.py` ➔ `rec_postprocess.py`)

- **Input:** Danh sách `N` mảnh ảnh dòng chữ đã xoay thẳng chiều từ Luồng 2.
- **Output:** Danh sách cặp kết quả `(text, score)` tương ứng với từng khung chữ.

```mermaid
flowchart TD
    C1["Danh sách ảnh dòng chữ phẳng"] --> C2["Sắp xếp tăng dần theo tỷ lệ W/H\n(Tối ưu padding trong từng batch)"]
    C2 --> C3["Resize chiều cao về 48px, giữ tỷ lệ rộng & Đệm biên\nTensor Batch: (B, 3, 48, W_max)"]
    C3 --> C4["Backbone SVTR (rec_svtrnet.py)\nPatch Embedding -> Local & Global Mixing -> Nén H: 48 -> 1"]
    C4 --> C5["Head (rec_ctc_head.py)\nChiếu tuyến tính ra ma trận Logits: (B, T, V)"]
    C5 --> C6["Giải mã CTC (CTCLabelDecode trong rec_postprocess.py)\nArgmax -> Gộp ký tự lặp liền kề -> Xóa token <blank>"]
    C6 --> C7["Tính điểm tự tin trung bình & Ghép với dt_boxes in kết quả"]
```

#### Giải phẫu chi tiết từng file trong Luồng 3:
1. **`tools/infer/predict_rec.py` (`TextRecognizer`):**
   - **Mẹo sắp xếp theo tỷ lệ khung hình (`argsort(width_list)`):** Trước khi chia batch (mặc định `rec_batch_num = 6`), code sắp xếp các ảnh dòng chữ từ ngắn nhất đến dài nhất. Nhờ vậy, các ảnh ngắn đi chung một batch và các ảnh dài đi chung một batch, tránh việc một ảnh dài `800px` ép 5 ảnh ngắn `100px` phải đệm thêm `700px` viền đen gây lãng phí tính toán.
2. **`ppocr/modeling/backbones/rec_svtrnet.py` (`SVTRNet` / `PPLCNetV3`):**
   - **Overlapping Patch Embedding:** Dùng 2 lớp tích chập `Conv2d` (`stride = 2`) chồng lên nhau biến ảnh `(B, 3, 48, W)` thành lưới token kích thước `(B, D, 12, W/4)`.
   - **3 giai đoạn trộn đặc trưng (Stages 1, 2, 3):** Xen kẽ các khối **Local Mixing** (Self-Attention trong cửa sổ nhỏ $7 \times 11$ để học nét chữ, dấu mũ, dấu thanh) và **Global Mixing** (Self-Attention toàn cục để học ngữ cảnh từ vựng), đồng thời dùng các tầng `Merging` nén dần chiều cao từ $12 \to 6 \to 3 \to 1$, giữ nguyên chiều ngang $T = W/4$.
3. **`ppocr/modeling/heads/rec_ctc_head.py` (`CTCHead`):**
   - Nhận chuỗi đặc trưng 1D kích thước `(B, T, D)` (với $T = W/4$ lát cắt thời gian từ trái sang phải).
   - Chiếu qua một lớp tuyến tính `nn.Linear(D, vocab_size)` để xuất ra ma trận logits `(B, T, V)` (trong đó $V$ là số ký tự trong file từ điển `vi_dict.txt` cộng thêm 1 token đặc biệt `<blank>` ở vị trí `0`).
4. **`ppocr/postprocess/rec_postprocess.py` (`CTCLabelDecode`):**
   - Lấy `argmax` theo trục từ điển $V$ tại mỗi cột thời gian $t = 1 \dots T$ để thu được chuỗi chỉ số thô độ dài $T$.
   - Áp dụng quy tắc rút gọn CTC (gộp ký tự trùng nhau liên tiếp và xóa bỏ `<blank>`), ánh xạ chỉ số sang ký tự tiếng Việt và tính điểm tự tin bằng trung bình xác suất của các ký tự được giữ lại.

---

### 4. Luồng 4: Huấn luyện, Chưng cất tri thức & Xuất mô hình (`tools/train.py` ➔ `tools/export_model.py`)

- **Input:** Tập ảnh + file nhãn (`det_gt.txt` hoặc `rec_gt.txt`) + file cấu hình `.yml`.
- **Output:** Trọng số huấn luyện (`.pdparams`) ➔ Mô hình suy luận tĩnh (`inference.pdmodel`, `inference.pdiparams`).

```mermaid
flowchart TD
    T1["Chạy tools/train.py (-c config.yml)"] --> T2["DataLoader + Augmentation (EastRandomCrop / RecAug)\n& Sinh nhãn hình học (Vatti Shrink / Border Map)"]
    T2 --> T3["Forward qua Model (Det hoặc Rec Multi-Head)"]
    T3 --> T4["Tính Loss (DBLoss hoặc CTCLoss + SARLoss + DistillationLoss)"]
    T4 --> T5["Backward + AdamW Optimizer + Cosine Warmup Scheduler + EMA"]
    T5 --> T6{"Hết epoch?"}
    T6 -- Chưa --> T2
    T6 -- Rồi --> T7["Đánh giá trên tập Val (Hmean / Acc) & Lưu best_accuracy.pdparams"]
    T7 --> T8["Chạy tools/export_model.py\nCắt bỏ nhánh phụ (SAR / Teacher / DB Threshold) -> Xuất inference.pdmodel"]
```

---

## Phần III. Hệ thống Công thức Toán học & Lý giải Chuyên sâu cho Từng Luồng

### 1. Toàn bộ Công thức & Lý giải — Luồng 1: Text Detection (DBNet)

#### A. Tiền xử lý ảnh nguyên trang (`predict_det.py`)
1. **Tính hệ số co giãn & Ép kích thước theo bội số của `32`:**
   $$\text{ratio} = \begin{cases} \dfrac{\text{limit\_side\_len}}{\max(H, W)} & \text{nếu } \max(H, W) > \text{limit\_side\_len} \\ 1.0 & \text{ngược lại} \end{cases}$$
   $$H_{\text{new}} = \max\left(32,\; \text{round}\left(\frac{H \cdot \text{ratio}}{32}\right) \times 32\right), \qquad W_{\text{new}} = \max\left(32,\; \text{round}\left(\frac{W \cdot \text{ratio}}{32}\right) \times 32\right)$$
   - *Lý do:* Mạng kim tự tháp đặc trưng (FPN) giảm kích thước ảnh qua 5 tầng tích chập với tổng hệ số chia $2^5 = 32$. Nếu kích thước ảnh gốc không chia hết cho `32` (ví dụ `1000px`), phép chia đôi liên tiếp sẽ sinh số lẻ làm lệch tọa độ khi phóng to (upsample) và cộng gộp các tầng đặc trưng.
2. **Chuẩn hóa phân phối màu theo thống kê ImageNet:**
   $$X_{\text{norm}}^{(c)} = \frac{X^{(c)} / 255.0 - \mu_c}{\sigma_c}, \qquad \mu = [0.485,\; 0.456,\; 0.406], \quad \sigma = [0.229,\; 0.224,\; 0.225]$$
   - *Lý do:* Đưa giá trị mỗi kênh màu về phân phối chuẩn có trung bình $0$, độ lệch chuẩn $1$, khớp hoàn toàn với trọng số Backbone đã tiền huấn luyện trên tập ImageNet.

#### B. Nhị phân hóa khả vi — Differentiable Binarization (`det_db_head.py`)
1. **Hàm bước nhảy nhị phân chuẩn (Không khả vi — Dùng trong các phương pháp cũ):**
   $$B_{i,j} = \begin{cases} 1 & \text{nếu } P_{i,j} \ge t \\ 0 & \text{nếu } P_{i,j} < t \end{cases}$$
   - *Nhược điểm:* Đạo hàm $\frac{\partial B_{i,j}}{\partial P_{i,j}} = 0$ ở mọi điểm $P_{i,j} \neq t$ và bằng $+\infty$ tại $P_{i,j} = t$, khiến thuật toán lan truyền ngược không thể cập nhật trọng số mạng qua bước cắt ngưỡng.
2. **Hàm nhị phân hóa khả vi xấp xỉ (DB — Đổi mới cốt lõi của DBNet):**
   $$\hat{B}_{i,j} = \frac{1}{1 + e^{-k(P_{i,j} - T_{i,j})}}, \qquad k = 50$$
   - *Lý do:* Thay ngưỡng cố định $t$ bằng **bản đồ ngưỡng thích nghi $T_{i,j}$** (do mạng tự dự đoán cho từng điểm ảnh) và thay hàm bậc thang bằng hàm Sigmoid nhân hệ số khuếch đại $k = 50$. Đường cong Sigmoid lúc này dựng đứng gần như một vách đá nhị phân nhưng vẫn **khả vi trơn tru**, với đạo hàm cực kỳ gọn:
     $$\frac{\partial \hat{B}_{i,j}}{\partial P_{i,j}} = k \hat{B}_{i,j}(1 - \hat{B}_{i,j}), \qquad \frac{\partial \hat{B}_{i,j}}{\partial T_{i,j}} = -k \hat{B}_{i,j}(1 - \hat{B}_{i,j})$$
   - Nhờ vậy, bất kỳ sai lệch nào tại ranh giới vùng chữ trên $\hat{B}$ đều tạo ra gradient mạnh kéo bản đồ xác suất $P$ và bản đồ ngưỡng $T$ tách bạch đường biên chữ–nền.

#### C. Toán hình học đa giác: Vatti Clipping (`make_shrink_map.py` & `db_postprocess.py`)
1. **Tính khoảng cách co biên $D$ để tạo nhãn huấn luyện (`make_shrink_map.py`):**
   $$D = \frac{A(1 - r^2)}{L}, \qquad r = 0.4$$
   - *Giải thích biến:* $A$ là diện tích đa giác nhãn gốc (tính theo công thức Shoelace), $L$ là chu vi đa giác, và $r = 0.4$ là tỷ lệ co (`shrink_ratio`).
   - *Lý do:* Thuật toán **Vatti Clipping** tịnh tiến các cạnh của đa giác gốc vào phía trong một khoảng $D$. Công thức tỷ lệ thuận với diện tích $A$ và tỷ lệ nghịch với chu vi $L$ đảm bảo các khung chữ dài và mảnh (1 dòng chữ) không bị co quá mức làm biến mất nhãn, đồng thời tạo ra "khe hở an toàn" giữa hai dòng chữ sát nhau.
2. **Tính khoảng cách nới biên $D'$ lúc suy luận (`db_postprocess.py`):**
   $$D' = \frac{A' \cdot \text{unclip\_ratio}}{L'}, \qquad \text{unclip\_ratio} \in [1.5,\; 2.0]$$
   - *Giải thích biến:* $A'$ và $L'$ là diện tích và chu vi của đa giác lõi chữ vừa tách được bằng `cv2.findContours`.
   - *Lý do:* Vì mô hình dự đoán phần lõi chữ đã bị thu nhỏ bởi hệ số $r = 0.4$ (tức diện tích lõi chỉ còn khoảng $r^2 = 0.16$ so với gốc), khi chạy thực tế ta phải bơm phồng đa giác ngược ra ngoài một khoảng $D'$ với $\text{unclip\_ratio} \approx 1.5 - 2.0$ để khung cắt mở rộng lại bao trọn nét chữ và dấu thanh tiếng Việt.
3. **Chấm điểm tự tin của từng khung chữ (`box_score_fast`):**
   $$\text{Score}(\mathcal{P}) = \frac{1}{|\mathcal{P}|} \sum_{(i, j) \in \mathcal{P}} P_{i,j}$$
   - *Lý do:* Tính trung bình cộng giá trị xác suất $P_{i,j}$ của toàn bộ các điểm ảnh nằm bên trong đa giác $\mathcal{P}$. Nếu $\text{Score}(\mathcal{P}) < \text{box\_thresh}$ (mặc định `0.6`), khung đó bị loại bỏ vì chỉ là nhiễu nền hoặc họa tiết giống chữ.

---

### 2. Toàn bộ Công thức & Lý giải — Luồng 2: Rectification & Direction Classifier

#### A. Biến đổi phối cảnh 4 điểm (`get_rotate_crop_image`)
1. **Tính kích thước khung chữ nhật đích từ 4 đỉnh tứ giác $(p_0, p_1, p_2, p_3)$:**
   $$W_{\text{crop}} = \max\left(\|p_1 - p_0\|_2,\; \|p_2 - p_3\|_2\right), \qquad H_{\text{crop}} = \max\left(\|p_3 - p_0\|_2,\; \|p_2 - p_1\|_2\right)$$
   - *Lý do:* Lấy độ dài cạnh lớn nhất theo chiều ngang và chiều dọc của tứ giác nghiêng làm kích thước chuẩn cho mảnh ảnh chữ nhật sau khi kéo phẳng, đảm bảo không bị mất mát độ phân giải ở đầu chữ gần camera.
2. **Ma trận biến đổi phối cảnh (Homography $H \in \mathbb{R}^{3 \times 3}$):**
   $$\begin{bmatrix} x' \\ y' \\ w' \end{bmatrix} = \begin{bmatrix} h_{11} & h_{12} & h_{13} \\ h_{21} & h_{22} & h_{23} \\ h_{31} & h_{32} & 1 \end{bmatrix} \begin{bmatrix} x \\ y \\ 1 \end{bmatrix}, \qquad u = \frac{x'}{w'}, \quad v = \frac{y'}{w'}$$
   - *Lý do:* Giải hệ 8 phương trình tuyến tính từ 4 cặp đỉnh tương ứng $\{(p_k) \leftrightarrow (u_k, v_k)\}_{k=0}^3$ để tìm 8 tham số của ma trận $H$, sau đó ánh xạ toàn bộ điểm ảnh bên trong tứ giác nghiêng về khung chữ nhật nằm ngang chuẩn xác.
3. **Quy tắc xoay ngang chữ viết dọc:**
   $$\text{Xoay } 90^\circ \text{ ngược chiều kim đồng hồ} \iff \frac{H_{\text{crop}}}{W_{\text{crop}}} \ge 1.5$$
   - *Lý do:* Các biển hiệu dọc hoặc cột chữ hẹp có chiều cao lớn hơn chiều rộng ít nhất $1.5$ lần sẽ được lật ngang để Luồng 3 đọc từ trái sang phải.

#### B. Phân loại hướng chữ (`predict_cls.py`)
1. **Resize giữ tỷ lệ & Đệm viền đen (`resize_norm_img`):**
   $$W_{\text{new}} = \min\left(192,\; \left\lceil 48 \cdot \frac{W_{\text{crop}}}{H_{\text{crop}}} \right\rceil\right), \qquad X_{\text{norm}} = \frac{X / 255.0 - 0.5}{0.5} \in [-1.0,\; 1.0]$$
   - *Lý do:* Cố định kích thước đầu vào mạng phân loại là `(3, 48, 192)`; nếu $W_{\text{new}} < 192$, toàn bộ cột từ $W_{\text{new}}$ đến `191` được điền giá trị `0.0` (zero-padding) để không làm méo tỷ lệ chữ.
2. **Xác suất nhị phân Softmax, Hàm mất mát & Ngưỡng lật ảnh:**
   $$p_k = \frac{e^{z_k}}{e^{z_0} + e^{z_1}} \quad (k \in \{0, 1\}), \qquad \mathcal{L}_{\text{cls}} = -\sum_{k=0}^{1} y_k \log(p_k)$$
   $$\text{Lật ngược } 180^\circ \iff (\arg\max_k p_k = 1) \;\land\; (p_1 > \text{cls\_thresh}), \qquad \text{cls\_thresh} = 0.9$$
   - *Lý do:* Mạng nén toàn bộ ảnh qua `GlobalAveragePooling` thành vector đặc trưng rồi chiếu ra 2 logit $z_0$ (góc $0^\circ$) và $z_1$ (góc $180^\circ$). Ngưỡng tự tin khắt khe `0.9` ngăn mô hình lật nhầm các chuỗi đối xứng tâm hoặc chữ số ngắn.

---

### 3. Toàn bộ Công thức & Lý giải — Luồng 3: Text Recognition (SVTR & CTC)

#### A. Tiền xử lý Batch động theo tỷ lệ khung hình (`predict_rec.py`)
1. **Tính tỷ lệ rộng/cao lớn nhất trong batch & Đệm biên:**
   $$r_{\max} = \max\left(\frac{W_{\text{img}}}{H_{\text{img}}},\; \max_{i \in \text{batch}} \frac{W_i}{H_i}\right), \qquad W_{\text{batch}} = \lfloor 48 \cdot r_{\max} \rfloor$$
   $$W_{\text{new}}^{(i)} = \min\left(W_{\text{batch}},\; \left\lceil 48 \cdot \frac{W_i}{H_i} \right\rceil\right), \qquad X_{\text{norm}}^{(i)} = \frac{X^{(i)} / 255.0 - 0.5}{0.5} \in [-1.0,\; 1.0]$$
   - *Lý do:* Thay vì ép cứng mọi dòng chữ về chiều rộng cố định `320px` (gây bóp nát chữ nếu câu dài `1000px`), PaddleOCR tính động chiều rộng $W_{\text{batch}}$ dựa trên bức ảnh dài nhất trong từng mini-batch đã được sắp xếp trước.

#### B. Kiến trúc SVTR — Visual Text Recognition (`rec_svtrnet.py`)
1. **Overlapping Patch Embedding:**
   $$X_0 = \text{Conv}_{3\times 3, s=2}\Big(\text{GELU}\big(\text{BN}(\text{Conv}_{3\times 3, s=2}(X_{\text{norm}}))\big)\Big) + E_{\text{pos}} \in \mathbb{R}^{B \times D \times \frac{H}{4} \times \frac{W}{4}}$$
   - *Lý do:* Dùng hai lớp tích chập nhân `3x3` bước nhảy `2` thay vì cắt mảnh không chồng lấn (non-overlapping như ViT gốc) giúp bảo toàn tính liên tục của các nét chữ mảnh và dấu thanh tiếng Việt nằm ở ranh giới giữa hai patch.
2. **Local Mixing (Window Self-Attention) & Global Mixing (Global Self-Attention):**
   $$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}} + M_{\text{local}}\right)V$$
   $$M_{\text{local}}(i, j) = \begin{cases} 0 & \text{nếu token } j \text{ nằm trong cửa sổ } (h_w \times w_w) \text{ quanh token } i \\ -\infty & \text{ngược lại} \end{cases}$$
   - *Lý do:*
     - Ở **Local Mixing** (thường cửa sổ $7 \times 11$), mặt nạ $M_{\text{local}}$ ép mỗi token chỉ chú ý tới các token lân cận để trích xuất đặc trưng hình thái nét chữ cục bộ (nét cong, dấu sắc/hỏi/ngã).
     - Ở **Global Mixing** ($M_{\text{local}} = 0$ toàn bộ), mọi token trên toàn dòng chữ tương tác trực tiếp với nhau để nắm bắt ngữ cảnh từ vựng và phân biệt ký tự với nền nhiễu.
3. **Subsampling / Merging (Nén chiều cao $H \to 1$, giữ nguyên chiều ngang $W/4$):**
   $$\left(\frac{48}{4},\; \frac{W}{4},\; D_1\right) \xrightarrow{\text{Conv stride }(2,1)} \left(6,\; \frac{W}{4},\; D_2\right) \xrightarrow{\text{Conv stride }(2,1)} \left(3,\; \frac{W}{4},\; D_3\right) \xrightarrow{\text{Pool }(3,1)} \left(1,\; \frac{W}{4},\; D_3\right)$$
   - *Lý do:* Áp dụng bước nhảy bất đối xứng `stride = (2, 1)` chỉ nén trục dọc từ $12 \to 6 \to 3 \to 1$ trong khi giữ nguyên hoàn toàn độ phân giải trục ngang $T = W/4$, tạo ra chuỗi đặc trưng 1D $(B, T, D_3)$ sẵn sàng cho lớp tuyến tính `CTCHead` chiếu ra logits $(B, T, V)$.

#### C. Giải mã & Hàm mất mát CTC (`rec_postprocess.py` & `rec_ctc_loss.py`)
1. **Hàm ánh xạ thu gọn $\mathcal{B}$ trong `CTCLabelDecode`:**
   - Gọi $\mathcal{V}' = \mathcal{V} \cup \{\epsilon\}$ là tập từ điển mở rộng với token rỗng `<blank>` ($\epsilon$, index `0`).
   - Với chuỗi dự đoán thô $\pi = (\pi_1, \pi_2, \dots, \pi_T)$ (trong đó $\pi_t = \arg\max_{k} z_{t,k}$), phép biến đổi $\mathcal{B}(\pi)$ thực hiện tuần tự 2 bước:
     1. **Gộp ký tự lặp liền kề:** $\text{collapse}(\text{"a-a-b-b-b"}) = \text{"a-b"}$.
     2. **Loại bỏ toàn bộ token $\epsilon$:** $\text{remove\_blank}(\text{"a-}\epsilon\text{-a"}) = \text{"aa"}$.
   - *Lý do:* Token $\epsilon$ đóng vai trò vách ngăn giúp mô hình phân biệt giữa **1 ký tự kéo dài trên nhiều cột pixel** (`o-o-o` $\to$ `"o"`) với **2 ký tự giống nhau đứng cạnh nhau** (`o-`$\epsilon$`-o` $\to$ `"oo"` trong từ `"Google"`).
2. **Tính điểm tự tin của dòng văn bản giải mã:**
   $$\text{Score}(Y) = \frac{1}{|S_{\text{kept}}|} \sum_{t \in S_{\text{kept}}} \max_{k} \text{softmax}(z_t)_k$$
   - *Lý do:* Chỉ lấy trung bình xác suất lớn nhất tại các bước thời gian $t \in S_{\text{kept}}$ được giữ lại sau khi xóa `<blank>` và ký tự trùng lặp.
3. **Hàm mất mát CTC Loss & Quy hoạch động Forward–Backward (`rec_ctc_loss.py`):**
   - Để khớp nhãn đúng $Y = (y_1, \dots, y_L)$ với chuỗi $T$ cột thời gian ($T \ge 2L + 1$), CTC chèn xen kẽ $\epsilon$ vào giữa mọi ký tự tạo thành chuỗi mở rộng độ dài $S = 2L + 1$:
     $$Y' = (\epsilon,\; y_1,\; \epsilon,\; y_2,\; \dots,\; \epsilon,\; y_L,\; \epsilon)$$
   - Xác suất tổng hợp của nhãn đúng $Y$ là tổng xác suất của **mọi đường đi căn chỉnh hợp lệ $\pi \in \mathcal{B}^{-1}(Y)$**:
     $$P(Y \mid X) = \sum_{\pi \in \mathcal{B}^{-1}(Y)} \prod_{t=1}^{T} p_{\pi_t}^t, \qquad \mathcal{L}_{\text{CTC}} = -\ln P(Y \mid X)$$
   - Thay vì vét cạn số lượng đường đi tăng theo hàm mũ, CTC tính chính xác $P(Y \mid X)$ trong thời gian $\mathcal{O}(T \cdot L)$ bằng **Quy hoạch động Forward ($\alpha_t(s)$) – Backward ($\beta_t(s)$)**:
     $$\alpha_t(s) = \begin{cases} \big(\alpha_{t-1}(s) + \alpha_{t-1}(s-1)\big) p_{Y'_s}^t & \text{nếu } Y'_s = \epsilon \text{ hoặc } Y'_s = Y'_{s-2} \\ \big(\alpha_{t-1}(s) + \alpha_{t-1}(s-1) + \alpha_{t-1}(s-2)\big) p_{Y'_s}^t & \text{ngược lại (được phép nhảy qua } \epsilon \text{ giữa 2 chữ khác nhau)} \end{cases}$$
     $$P(Y \mid X) = \alpha_T(2L + 1) + \alpha_T(2L)$$
   - *Lý do:* Quy hoạch động tự động dò tìm mọi cách căn chỉnh vị trí chữ cái trên ảnh mà không cần gán nhãn tọa độ từng ký tự đơn lẻ.

---

### 4. Toàn bộ Công thức & Lý giải — Luồng 4: Training Losses, Distillation & Metrics

#### A. Hàm mất mát tổng hợp của Detection (`det_db_loss.py`)
$$\mathcal{L}_{\text{det}} = \mathcal{L}_s + \alpha \mathcal{L}_b + \beta \mathcal{L}_t, \qquad \alpha = 1.0,\; \beta = 10.0$$

1. **Loss bản đồ xác suất $\mathcal{L}_s$ (Binary Cross-Entropy + OHEM):**
   $$\mathcal{L}_s = -\frac{1}{|S_l|} \sum_{i \in S_l} \left[ y_i \ln P_i + (1 - y_i) \ln(1 - P_i) \right]$$
   - *Lý do:* Trên một trang tài liệu, số pixel nền trắng chiếm tới $90\% - 95\%$, còn pixel chữ chỉ chiếm $5\% - 10\%$. Nếu tính loss trên toàn bộ ảnh, gradient của nền trắng sẽ đè bẹp vùng chữ. Thuật toán **OHEM (Online Hard Example Mining)** chọn tập con $S_l$ gồm toàn bộ pixel chữ (positive) và chỉ lấy các pixel nền có loss cao nhất (hard negatives) theo tỷ lệ `pos : neg = 1 : 3`.
2. **Loss bản đồ nhị phân $\mathcal{L}_b$ (Dice Loss):**
   $$\mathcal{L}_b = 1 - \frac{2 \sum_{i} \hat{B}_i G_i + \epsilon}{\sum_{i} \hat{B}_i + \sum_{i} G_i + \epsilon}$$
   - *Lý do:* Đo trực tiếp độ chồng lấn vùng (tương tự chỉ số IoU) giữa bản đồ nhị phân khả vi $\hat{B}$ và nhãn co $G$, miễn nhiễm với sự mất cân bằng diện tích giữa chữ và nền.
3. **Loss bản đồ ngưỡng $\mathcal{L}_t$ (Masked L1 Loss):**
   $$\mathcal{L}_t = \frac{1}{|G_d|} \sum_{i \in G_d} \left| T_i - G_i^{\text{border}} \right|$$
   - *Lý do:* Chỉ tính sai số tuyệt đối $L_1$ bên trong dải viền hẹp $G_d$ bao quanh ranh giới đa giác chữ (được tạo bởi `make_border_map.py`), ép mạng dự đoán bản đồ ngưỡng $T$ sắc nét ngay tại đường biên chuyển tiếp giữa chữ và nền.

#### B. Huấn luyện dẫn đường GTC & Chưng cất tri thức CML (`rec_multi_loss.py`, `distillation_loss.py`)
1. **GTC — Guided Training of CTC (`rec_multi_head.py`):**
   $$\mathcal{L}_{\text{GTC}} = \mathcal{L}_{\text{CTC}} + \lambda \mathcal{L}_{\text{Attention (SAR / NRTR)}}, \qquad \lambda = 1.0$$
   - *Lý do:* Khi huấn luyện, nhánh Attention (giải mã tự hồi quy có ngữ cảnh mạnh) chạy song song để kéo đặc trưng của Backbone hội tụ chuẩn xác; khi xuất model (`export_model.py`), nhánh Attention bị cắt bỏ hoàn toàn để đạt tốc độ suy luận tối đa của CTC.
2. **CML — Collaborative Mutual Learning (Chưng cất tri thức trong PP-OCRv3/v4):**
   $$\mathcal{L}_{\text{CML}} = \mathcal{L}_{\text{CTC}}(S_1, Y) + \mathcal{L}_{\text{CTC}}(S_2, Y) + \gamma_1 \Big( D_{\text{KL}}(P_T \,\|\, P_{S_1}) + D_{\text{KL}}(P_T \,\|\, P_{S_2}) \Big) + \gamma_2 \Big( D_{\text{KL}}(P_{S_1} \,\|\, P_{S_2}) + D_{\text{KL}}(P_{S_2} \,\|\, P_{S_1}) \Big)$$
   $$\text{trong đó } D_{\text{KL}}(P \,\|\, Q) = \sum_{t=1}^{T} \sum_{k=1}^{V} P_{t,k} \ln\left(\frac{P_{t,k}}{Q_{t,k}}\right)$$
   - *Lý do:* Cho mô hình Thầy lớn ($T$) truyền tri thức phân phối xác suất mềm (soft logits) cho hai mô hình Trò nhỏ ($S_1, S_2$), đồng thời hai mô hình Trò học chéo lẫn nhau qua phân kỳ KL-Divergence để đạt độ chính xác gần bằng mô hình lớn với kích thước chỉ vài MB.

#### C. Lập lịch tối ưu hóa & Chỉ số đánh giá chuẩn (`tools/eval.py`)
1. **Cosine Annealing Learning Rate với Linear Warmup:**
   $$\eta_t = \begin{cases} \eta_{\max} \cdot \dfrac{t}{T_{\text{warmup}}} & \text{nếu } t \le T_{\text{warmup}} \\[8pt] \eta_{\min} + \dfrac{1}{2}(\eta_{\max} - \eta_{\min})\left(1 + \cos\left(\pi \dfrac{t - T_{\text{warmup}}}{T_{\max} - T_{\text{warmup}}}\right)\right) & \text{nếu } t > T_{\text{warmup}} \end{cases}$$
   - *Lý do:* Tăng tuyến tính tốc độ học trong vài epoch đầu (`Warmup`) để ổn định gradient của SVTR/DBNet, sau đó giảm mượt theo đường cong Cosine về $\eta_{\min}$ giúp mô hình hội tụ sâu.
2. **Chỉ số đánh giá Detection — IoU & Hmean (F1-Score):**
   $$\text{IoU}(B_{\text{pred}}, B_{\text{gt}}) = \frac{\text{Area}(B_{\text{pred}} \cap B_{\text{gt}})}{\text{Area}(B_{\text{pred}} \cup B_{\text{gt}})} \ge 0.5, \qquad \text{Hmean} = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$$
   - *Lý do:* Một khung chữ dự đoán được tính là đúng (True Positive) khi độ chồng lấn diện tích $\text{IoU}$ với nhãn gốc đạt từ $0.5$ trở lên; $\text{Hmean}$ cân bằng giữa tỷ lệ bắt trúng (Recall) và tỷ lệ không bắt nhầm nhiễu (Precision).
3. **Chỉ số đánh giá Recognition — Accuracy & Normalized Edit Distance ($1 - \text{NED}$):**
   $$\text{Acc} = \frac{1}{N} \sum_{i=1}^{N} \mathbb{I}\left(\hat{Y}_i = Y_i^*\right), \qquad 1 - \text{NED} = 1 - \frac{1}{N} \sum_{i=1}^{N} \frac{\text{Levenshtein}(\hat{Y}_i, Y_i^*)}{\max(|\hat{Y}_i|, |Y_i^*|)}$$
   - *Lý do:* $\text{Acc}$ yêu cầu chuỗi dự đoán $\hat{Y}_i$ phải khớp tuyệt đối $100\%$ từng dấu thanh với nhãn đúng $Y_i^*$, trong khi $1 - \text{NED}$ (dựa trên khoảng cách chỉnh sửa Levenshtein) đo mức độ giống nhau theo từng ký tự.

---

## Phần IV. Bảng Tra cứu Tổng hợp Luồng Dữ liệu, Kích thước Tensor & File Cốt lõi

| Luồng | Giai đoạn | File cốt lõi trong Repo | Shape Tensor đầu vào | Shape Tensor đầu ra | Công thức / Thuật toán hạt nhân |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Luồng 1** | Tiền xử lý Det | `tools/infer/predict_det.py` | `(H, W, 3)` | `(1, 3, H_new, W_new)` | Ép cạnh chia hết cho `32`, chuẩn hóa $\mu, \sigma$ ImageNet |
| **Luồng 1** | Mạng DBNet | `ppocr/modeling/heads/det_db_head.py` | `(1, C, H/4, W/4)` | `P, T, B_hat: (1, 1, H, W)` | Nhị phân hóa khả vi $\hat{B} = \sigma(k(P - T))$, $k=50$ |
| **Luồng 1** | Hậu xử lý Det | `ppocr/postprocess/db_postprocess.py` | `P: (1, 1, H, W)` | `dt_boxes: (N, 4, 2)` | `cv2.findContours` + Vatti Unclip $D' = \frac{A' \cdot r_{\text{unclip}}}{L'}$ |
| **Luồng 2** | Cắt & Kéo phẳng | `tools/infer/utility.py` | Ảnh gốc + `(N, 4, 2)` | `N` ảnh `(H_i, W_i, 3)` | Biến đổi phối cảnh Homography $3\times 3$ + Xoay $90^\circ$ nếu $H/W \ge 1.5$ |
| **Luồng 2** | Phân loại hướng | `tools/infer/predict_cls.py` | `(N, 3, 48, 192)` | `(N, 2)` + Ảnh xoay $0^\circ$ | `PPLCNet` + Softmax 2 lớp + Lật $180^\circ$ nếu $p_1 > 0.9$ |
| **Luồng 3** | Tiền xử lý Rec | `tools/infer/predict_rec.py` | `N` ảnh `(H_i, W_i, 3)` | `(B, 3, 48, W_batch)` | Sắp xếp theo $W/H$, resize $H=48$, đệm zero-padding |
| **Luồng 3** | Backbone SVTR | `ppocr/modeling/backbones/rec_svtrnet.py` | `(B, 3, 48, W_batch)` | `(B, 1, W/4, D)` | Overlapping Patch + Local/Global Mixing + Nén $H \to 1$ |
| **Luồng 3** | Head & Giải mã | `rec_ctc_head.py`<br>`rec_postprocess.py` | `(B, T, D)` ($T = W/4$) | `(B, T, V)` ➔ `[(text, score)]` | Chiếu logits + Ánh xạ CTC $\mathcal{B}$ (gộp lặp, xóa `<blank>`) |
| **Luồng 4** | Huấn luyện & Xuất | `det_db_loss.py`<br>`rec_ctc_loss.py`<br>`tools/export_model.py` | Logits & Ground Truth | Loss scalar & `inference.pdmodel` | BCE+OHEM, Dice, Masked L1, CTC Forward-Backward, GTC & CML |