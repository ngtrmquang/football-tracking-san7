# football-tracking-san7
End-to-end Computer Vision pipeline for 7-a-side football player &amp; ball tracking, team classification, and 2D tactical radar mapping using YOLO11, ByteTrack/BoT-SORT, and OpenCV.


# Pipeline Triển Khai Football Tracking Sân 7 (A–Z)

> **Tài liệu Kỹ thuật Đồ án Computer Vision:** Lộ trình thực hiện 8 bước hoàn chỉnh với bộ công cụ 100% miễn phí, không giới hạn tài nguyên và tối ưu cho nhóm mới bắt đầu.

---

## Tổng quan Bộ công cụ 100% Miễn phí (Không giới hạn)

Hệ thống được thiết kế để tránh hoàn toàn các rào cản về giới hạn lượt xuất dữ liệu hay ngắt kết nối GPU giữa chừng trong quá trình huấn luyện mô hình.

| Khâu thực hiện | Công cụ khuyên dùng | Lý do lựa chọn thay thế dịch vụ giới hạn |
| :--- | :--- | :--- |
| **Tải & cắt video** | `yt-dlp` + `ffmpeg` | Miễn phí 100%, giữ nguyên độ phân giải gốc 1080p, cắt chính xác đến từng giây. |
| **Gán nhãn ảnh (Detection)** | **X-AnyLabeling** (chạy offline trên máy) | Mã nguồn mở, **không giới hạn số ảnh và số lần export** (tránh giới hạn 10 credit/tháng của Roboflow Free), hỗ trợ tự động vẽ box bằng YOLO ngay trên máy. |
| **Gán nhãn video (Tracking GT)** | **CVAT** (bản free hoặc Docker local) | Tích hợp **Track Interpolation** (vẽ frame 1 và frame 15, công cụ tự điền frame 2–14), xuất thẳng định dạng chuẩn **MOT 1.1** để đo HOTA/MOTA. |
| **Augmentation** | Online Augmentation của **Ultralytics** + **Albumentations** | Tăng cường dữ liệu trực tiếp trong lúc huấn luyện, không tốn dung lượng lưu trữ ổ cứng hay credit đám mây. |
| **Training GPU** | **Kaggle Notebooks** (chính) + **Google Colab** (test nhanh) | Kaggle cấp miễn phí cố định **30 giờ/tuần với GPU T4 × 2**, chạy ngầm tối đa **12 tiếng liên tục** ngay cả khi đóng trình duyệt (cả nhóm 4 người có 120 giờ GPU/tuần). |
| **Code, Tracking & Đánh giá** | `ultralytics`, `supervision`, `boxmot`, `opencv-python`, `scikit-learn`, `TrackEval` | Toàn bộ là thư viện Python mã nguồn mở, cài đặt trực tiếp thông qua trình quản lý gói `pip`. |

---

## Bước 1: Thu thập dữ liệu (Data Collection)

- **Nguồn dữ liệu:** Các trận bóng đá sân 7 chuyên nghiệp trên YouTube thuộc hệ thống giải **HPL, VPL, SPL của VietFootball**.
- **Tiêu chí chọn video (quyết định 70% độ ổn định của hệ thống):**
  - Chọn **5–6 trận đấu khác nhau** để đa dạng hóa màu áo, mặt cỏ nhân tạo và điều kiện ánh sáng (kết hợp cả trận ban ngày lẫn trận buổi tối dưới đèn pha).
  - Chỉ chọn các đoạn quay từ **camera chính trên cao (Main/Tactical Cam)**, độ phân giải **1080p (1920×1080)**, góc máy rộng và ít thao tác zoom cận cảnh.
  - **Tuyệt đối tránh:** Video quay bằng điện thoại sát đường biên bị rung lắc, các tình huống phát lại quay chậm (replay) hoặc cảnh quay cận mặt cầu thủ.
- **Quy mô tập dữ liệu khuyên dùng:** Lấy **12–15 clip** (mỗi clip 20–30 giây) từ 5 trận làm tập huấn luyện Detection; để dành riêng **2 clip (10–15 giây/clip)** từ **1 trận hoàn toàn mới** làm tập kiểm thử Tracking và Demo.

```bash
# 1. Tải video 1080p không kèm âm thanh để tối ưu dung lượng
yt-dlp -f "bestvideo[height<=1080][ext=mp4]" -o "match1.mp4" "YOUTUBE_URL"

# 2. Cắt đoạn gameplay sạch dài 30 giây từ phút 05:10 đến 05:40
ffmpeg -ss 00:05:10 -to 00:05:40 -i match1.mp4 -c copy clip_match1_01.mp4
```

---

## Bước 2: Tiền xử lý & Chia tập dữ liệu (Data Processing)

1. **Trích xuất khung hình (1–2 FPS):** Không trích xuất đủ 30 FPS cho bài toán Detection vì các khung hình liên tiếp sẽ trùng lặp thông tin. Trích khoảng **1 đến 2 ảnh/giây** để thu về **500–800 ảnh** chất lượng cao:
   ```bash
   ffmpeg -i clip_match1_01.mp4 -vf fps=1.5 frames_match1/m1_%04d.jpg
   ```
2. **Làm sạch dữ liệu (Data Cleaning):** Loại bỏ thủ công các ảnh bị lỗi chuyển cảnh, mờ nhòe toàn khung hình do camera lia quá nhanh, hoặc bị bảng đồ họa tỷ số che khuất mặt sân.
3. **Chia tập Train / Val / Test chống rò rỉ dữ liệu (Data Leakage):** Không gộp chung toàn bộ ảnh rồi chia ngẫu nhiên (tránh tình trạng khung hình giây thứ 10 nằm ở Train nhưng giây 10.5 nằm ở Val gây ảo giác mAP cao). Thực hiện **Group Split theo từng trận đấu**:
   - **Train (~70–75%):** Toàn bộ khung hình từ Trận 1, 2, 3, 4.
   - **Val (~15%):** Toàn bộ khung hình từ Trận 5.
   - **Test (~10–15%):** Toàn bộ khung hình từ Trận 6 (màu áo và góc sân hoàn toàn độc lập).

---

## Bước 3: Gán nhãn dữ liệu (Data Labeling)

- **Bộ 4 nhãn chuẩn (định dạng YOLO):** `0: player` (cầu thủ đang thi đấu trong sân), `1: goalkeeper` (thủ môn — tách riêng để không gây nhiễu bước phân màu áo), `2: referee` (trọng tài), và `3: ball` (quả bóng).
- **Quy tắc thống nhất cho cả nhóm:**
  - **Chỉ gán nhãn người ở bên trong đường biên sân.** Bỏ qua toàn bộ khán giả, huấn luyện viên và cầu thủ dự bị đứng ngoài đường biên.
  - Khung bao (bounding box) ôm sát từ đỉnh đầu đến bàn chân; nếu cầu thủ bị che khuất một phần vẫn gán nhãn phần nhìn thấy. Quả bóng bị mờ chuyển động nhẹ vẫn gán nhãn; bỏ qua nếu bị che khuất 100%.
- **Quy trình gán nhãn bán tự động tiết kiệm 70% thời gian:**
  - *Bước 3a:* Chạy script Python với mô hình `yolo11m.pt` (pretrained COCO) lên toàn bộ 600 ảnh để xuất file nhãn nháp `.txt` (ánh xạ lớp `person` $\rightarrow$ `0: player`, `sports ball` $\rightarrow$ `3: ball`).
  - *Bước 3b:* Mở thư mục ảnh và nhãn nháp bằng **X-AnyLabeling** trên máy tính. Khoảng 80–90% khung bao cầu thủ đã được tạo sẵn; thành viên chỉ cần xóa các box thừa ngoài biên, đổi nhãn thủ môn/trọng tài và vẽ bổ sung quả bóng.
  - *Bước 3c (cho 1–2 clip Test Tracking ~250 frame):* Tải clip lên **CVAT**, sử dụng chế độ **Track** (vẽ ở frame đầu, nhảy 10–15 frame kéo box sang vị trí mới để công cụ tự nội suy), sau đó xuất định dạng **MOT 1.1 (`gt.txt`)**.

---

## Bước 4: Tăng cường dữ liệu (Data Augmentation)

Sử dụng trực tiếp cơ chế **Online Augmentation** của Ultralytics kết hợp cài đặt thư viện `albumentations` (Ultralytics tự động kích hoạt các phép biến đổi làm mờ và ánh sáng của Albumentations khi thư viện có sẵn trong môi trường).

- **Các tham số NÊN BẬT (phù hợp đặc thù sân 7):** `fliplr: 0.5` (lật ngang đối xứng sân bóng); `hsv_h: 0.015`, `hsv_s: 0.5`, `hsv_v: 0.4` (thích ứng ánh sáng ban ngày và đèn pha buổi tối); `scale: 0.4`, `translate: 0.1` (mô phỏng góc máy xa/gần); `mosaic: 1.0` kèm `close_mosaic: 10` (học tình huống chồng lấn đông người và vật thể nhỏ, tắt ở 10 epoch cuối để tinh chỉnh tọa độ); và **Blur / Motion Blur** (xác suất ~0.05–0.1) để nhận diện bóng khi sút mạnh.
- **Các tham số CẤM DÙNG:** `flipud: 0.0` (không lật ngược trên-dưới), `degrees: 0.0` (không xoay nghiêng khung hình), và `erasing: 0.0`, `mixup: 0.0` (tránh xóa mất hoặc làm mờ quả bóng vốn chỉ chiếm vài pixel).

---

## Bước 5: Huấn luyện Model Detection (Trên Kaggle T4 × 2)

Lựa chọn kiến trúc **YOLO11s** hoặc **YOLOv8m**. Điểm mấu chốt quyết định độ chính xác trên sân 7 là thiết lập kích thước ảnh đầu vào **`imgsz=1280`**: ở mức mặc định 640, quả bóng trong video 1080p bị thu nhỏ còn khoảng 6 pixel nên rất dễ bị bỏ sót; nâng lên 1280 giúp chỉ số AP của lớp `ball` cải thiện rõ rệt.

```python
from ultralytics import YOLO

model = YOLO("yolo11s.pt")
model.train(
    data="/kaggle/input/football-7v7/data.yaml",
    epochs=80,
    imgsz=1280,
    batch=8,               # Giảm xuống 4 nếu gặp lỗi Out of Memory
    device=[0, 1],         # Tận dụng song song 2 GPU T4 của Kaggle
    patience=20,           # Early stopping chống overfitting
    fliplr=0.5, flipud=0.0, degrees=0.0,
    hsv_h=0.015, hsv_s=0.5, hsv_v=0.4,
    mosaic=1.0, close_mosaic=10, erasing=0.0,
    project="runs_7v7", name="yolo11s_1280"
)
```

> **Lưu ý thực nghiệm:** Lưu lại trọng số của 3 mốc thí nghiệm để lập bảng đối chiếu trong báo cáo: (1) Pretrained COCO/sân 11 gốc chạy trên tập Test sân 7; (2) Fine-tune sân 7 tại `imgsz=640`; và (3) Fine-tune sân 7 tại `imgsz=1280` kết hợp Augmentation tối ưu.

---

## Bước 6: Tracking & Hậu xử lý (Tách riêng Cầu thủ & Quả bóng)

1. **Lọc vùng quan tâm mặt sân (ROI Filter):** Trước khi đưa bounding box vào bộ theo dõi, lấy tọa độ điểm chân cầu thủ `(x_center, y_bottom)` kiểm tra qua hàm `cv2.pointPolygonTest(pitch_polygon, point, False)`. Nếu giá trị trả về `< 0` (nằm ngoài đường biên), loại bỏ ngay lập tức để triệt tiêu nhiễu khán giả.
2. **Luồng 1 — Multi-Object Tracking cho Cầu thủ, Thủ môn & Trọng tài:** Chạy đối chiếu trực tiếp 3 thuật toán mã nguồn mở trên cùng trọng số `best.pt`:
   - **ByteTrack:** Tốc độ xử lý cao, duy trì tốt các khung bao có độ tin cậy thấp khi cầu thủ bị che khuất một phần.
   - **BoT-SORT** (`tracker="botsort.yaml"`): Tích hợp sẵn cơ chế bù chuyển động camera (CMC), hạn chế hiện tượng nhảy ID khi camera sân 7 lia ngang.
   - **OC-SORT** (thư viện `boxmot`): Xử lý hiệu quả các tình huống cầu thủ sân 7 ngoặt bóng và đổi hướng đột ngột.
3. **Luồng 2 — Hậu xử lý Quả bóng (Outlier Filtering + Linear Interpolation):**
   - Tại mỗi khung hình, chọn 1 phát hiện `ball` có điểm tin cậy cao nhất.
   - **Lọc nhiễu nhảy vị trí ảo (Outlier Filter):** Nếu khoảng cách dịch chuyển của bóng giữa 2 khung hình liên tiếp vượt ngưỡng thực tế (ví dụ $> 120\text{--}150$ pixel/frame), đánh dấu là nhận diện nhầm (giày trắng, vạch vôi) và gán giá trị `NaN`.
   - **Nội suy quỹ đạo mất dấu:** Lưu chuỗi tọa độ `(x, y)` vào `pandas.DataFrame` và áp dụng `.interpolate(method='linear', limit=10)` để nối mượt các đoạn bóng bị cầu thủ che khuất trong tối đa 10 khung hình.

---

## Bước 7: Phân tích chiến thuật & Trực quan hóa

- **Phân đội tự động (Team Classification — K-Means + Lọc cỏ HSV):** Chỉ áp dụng trên lớp `player`. Cắt vùng áo (từ 15% đến 50% chiều cao box, 25% đến 75% chiều rộng box), lọc bỏ các điểm ảnh màu xanh cỏ trong không gian HSV, sau đó huấn luyện **K-Means (`n_clusters=2`)** bằng `scikit-learn` trên 30–50 khung hình đầu để xác định 2 tâm màu áo. Sử dụng cơ chế **bỏ phiếu đa số (Majority Vote)** theo lịch sử `track_id` để màu đội của từng cầu thủ không bị nhấp nháy.
- **Tính tỷ lệ kiểm soát bóng (Ball Possession):** Đo khoảng cách Euclid từ tâm bóng đến điểm chân các cầu thủ. Nếu cầu thủ gần nhất nằm trong bán kính ngưỡng (ví dụ `< 60 px`), gán quyền kiểm soát khung hình đó cho đội của cầu thủ này; nếu không có cầu thủ nào đủ gần, giữ nguyên trạng thái kiểm soát của đội trước đó và hiển thị thanh tỷ lệ `% Possession`.
- **Bản đồ 2D sân 7 (Bird's-Eye View Radar) & Heatmap:** Với camera cố định hoặc ít lia, chọn 4 điểm mốc góc sân trên khung hình và dùng `cv2.getPerspectiveTransform` ánh xạ sang mặt sân 2D kích thước chuẩn **60m × 40m** (tỷ lệ `600 × 400 px`). Chiếu tọa độ chân cầu thủ qua ma trận Homography để vẽ mini-map chiến thuật, biểu đồ nhiệt di chuyển (dùng `cv2.GaussianBlur`), và tính tốc độ (km/h) cùng quãng đường di chuyển (m) qua bộ lọc trung bình trượt 5–10 khung hình. *(Nếu sử dụng video camera lia ngang mạnh, có thể bổ sung mô hình YOLO-Pose nhận diện các điểm giao vạch sân để cập nhật ma trận Homography động theo từng khung hình).*

---

## Bước 8: Đánh giá định lượng & Cấu trúc mã nguồn

Để phần thực nghiệm trong báo cáo đạt tính thuyết phục cao, nhóm cần tổng hợp đầy đủ 4 nhóm bảng kết quả sau:

- **Bảng Detection (trên tập Test sân 7):** Đối chiếu *Pretrained gốc* vs. *Fine-tuned 640* vs. *Fine-tuned 1280* theo các chỉ số `mAP@50`, `mAP@50-95`, `AP_player`, `AP_ball` và tốc độ xử lý `FPS`.
- **Bảng Tracking (trên clip Test GT chuẩn MOT 1.1):** So sánh **ByteTrack**, **BoT-SORT** và **OC-SORT** qua các thước đo `HOTA`, `MOTA`, `IDF1` và `ID Switches` (sử dụng `TrackEval` hoặc `py-motmetrics`).
- **Bảng Ablation Study:** Đánh giá hiệu quả của từng module tự phát triển — (a) Trước và sau khi áp dụng **ROI Filter** (mức giảm tỷ lệ False Positives từ khán giả ngoài biên); (b) Trước và sau khi áp dụng **Ball Outlier Filter + Interpolation** (mức tăng tỷ lệ khung hình nhận diện đúng quả bóng).
- **Bảng Related Work / SOTA:** Tổng hợp thông số chuẩn trên SoccerNet-Tracking và SportsMOT làm cơ sở tham chiếu học thuật.

### Cấu trúc thư mục dự án chuẩn trên GitHub

```text
football-tracking-san7/
├── data/
│   ├── raw_videos/             # Video gốc cắt từ YouTube (đưa vào .gitignore)
│   ├── dataset_yolo/           # images/{train,val,test}, labels/{train,val,test}, data.yaml
│   └── tracking_gt/            # File gt.txt xuất từ CVAT cho clip kiểm thử
├── notebooks/
│   ├── 01_train_kaggle.ipynb   # Notebook huấn luyện YOLO11s trên Kaggle T4 x2
│   └── 02_eval_tracking.ipynb  # Tính HOTA, MOTA, IDF1 đối chiếu 3 thuật toán tracking
├── src/
│   ├── extract_frames.py       # Trích xuất khung hình 1-2 FPS + auto-label nháp bằng COCO YOLO
│   ├── roi_filter.py           # Lọc bỏ khán giả và cầu thủ dự bị ngoài đường biên
│   ├── tracker.py              # Khởi tạo và chạy ByteTrack / BoT-SORT / OC-SORT
│   ├── ball_postprocess.py     # Lọc nhiễu vị trí ảo + nội suy tuyến tính quả bóng
│   ├── team_classifier.py      # Phân màu áo K-Means + lọc cỏ HSV + Majority Voting
│   ├── homography_2d.py        # Chiếu 2D sân 7 (60x40m), Heatmap, Tốc độ & Quãng đường
│   └── visualizer.py           # Vẽ vòng tròn định vị, thanh Possession và Mini-map 2D
├── weights/                    # Lưu trữ trọng số best.pt sau huấn luyện
├── main.py                     # Tệp thực thi toàn bộ pipeline xuất video kết quả
└── requirements.txt
```

### Kế hoạch triển khai 4 tuần cho nhóm

| Thời gian | Mục tiêu trọng tâm | Hạng mục công việc cụ thể |
| :--- | :--- | :--- |
| **Tuần 1** | Dữ liệu & Gán nhãn | Thu thập video giải HPL/VPL góc cao, cắt clip, trích xuất ~600 ảnh, chạy auto-label nháp và chia đều cả nhóm sửa nhãn trên X-AnyLabeling (~150 ảnh/người) + tạo 1 clip GT tracking trên CVAT. |
| **Tuần 2** | Detection & Tracking | Tải dữ liệu lên Kaggle, chạy 3 mốc thí nghiệm Detection (`640` vs. `1280`), hoàn thiện bộ lọc ROI và chạy đối chiếu 3 thuật toán ByteTrack, BoT-SORT, OC-SORT. |
| **Tuần 3** | Phân tích & 2D Radar | Xây dựng module nội suy bóng, phân loại đội bằng K-Means, tính tỷ lệ kiểm soát bóng, thiết lập ma trận Homography chiếu lên sơ đồ 2D sân 7 và biểu đồ Heatmap. |
| **Tuần 4** | Đánh giá & Báo cáo | Xuất toàn bộ bảng số liệu định lượng (mAP, HOTA/MOTA/IDF1, Ablation Study), kết xuất video demo 1080p hoàn chỉnh và hoàn thiện báo cáo cùng slide thuyết trình. |
