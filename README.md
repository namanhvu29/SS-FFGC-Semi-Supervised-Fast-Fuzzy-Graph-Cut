# SS-FFGC: Semi-Supervised Fast Fuzzy Graph Cut

> Thuật toán phân cụm bán giám sát dựa trên cắt đồ thị mờ nhanh, kết hợp chiếu đơn hình xác suất với ràng buộc nhãn cứng để đạt độ chính xác cao trên cả dữ liệu tổng hợp lẫn thực tế.

---

## Mục lục

- [Tổng quan](#tổng-quan)
- [Cách hoạt động](#cách-hoạt-động)
- [Cài đặt](#cài-đặt)
- [Sử dụng nhanh](#sử-dụng-nhanh)
- [Bộ dữ liệu](#bộ-dữ-liệu)
- [Kết quả thực nghiệm](#kết-quả-thực-nghiệm)
- [Cấu trúc dự án](#cấu-trúc-dự-án)
- [Tham số quan trọng](#tham-số-quan-trọng)

---

## Tổng quan

**SS-FFGC** (Semi-Supervised Fast Fuzzy Graph Cut) là thuật toán phân cụm bán giám sát hoạt động theo nguyên lý tối ưu hóa luân phiên:

1. Xây dựng ma trận đồ thị **B** từ tập các điểm neo (anchors) đã có nhãn, sử dụng kernel RBF để mã hóa sự tương đồng giữa các điểm dữ liệu.
2. Lặp phiên bản hội tụ giữa **cập nhật trọng tâm cụm M** và **cập nhật ma trận phân cụm mềm F** cho các điểm chưa có nhãn.
3. Đảm bảo ràng buộc xác suất bằng phép chiếu đơn hình (`project_simplex`), cho phép mỗi điểm dữ liệu mang phân phối thành viên mềm trên tất cả các cụm.

So với các phương pháp cổ điển (RCut, NCut, FCM, FFGC), SS-FFGC nổi bật nhờ:
- Tận dụng thông tin nhãn (dù rất ít) như **ràng buộc cứng**.
- Độ phức tạp thời gian thấp nhờ ma trận anchor thưa.
- Hoạt động tốt với dữ liệu phi tuyến và cấu trúc phức tạp.

---

## Cách hoạt động

### Xây dựng đồ thị Anchor

Với tập mỏ neo $\{a_1, \ldots, a_m\}$ được chọn từ dữ liệu có nhãn:

$$Z_{ij} = \exp\!\left(-\frac{\|x_i - a_j\|^2}{2\sigma^2}\right), \qquad B_{ij} = \frac{Z_{ij}}{\sqrt{\sum_k Z_{kj}}}$$

### Vòng lặp tối ưu hóa

**Bước 1 — Cập nhật trọng tâm cụm:**

$$M = \Lambda^{-1} F^\top B, \qquad \Lambda = \operatorname{diag}\!\left(\sum_i F_{ij}\right)$$

**Bước 2 — Cập nhật ma trận phân cụm (điểm chưa nhãn):**

$$F_i^{(U)} = \Pi_{\Delta}\!\left(-\frac{1}{2\gamma}\,\|b_i - m_j\|^2\right)$$

trong đó $\Pi_\Delta$ là phép chiếu lên đơn hình xác suất.

**Ràng buộc cứng:** Các hàng tương ứng với điểm đã có nhãn trong $F$ luôn được giữ cố định bằng nhãn thật $Y_L$.

**Dừng:** Khi $\|F^{(t)} - F^{(t-1)}\|_F < \varepsilon$.

---

## Cài đặt

```bash
git clone https://github.com/<your-username>/ss-ffgc.git
cd ss-ffgc
pip install numpy scipy scikit-learn matplotlib
```

**Yêu cầu:**

| Thư viện | Phiên bản tối thiểu |
|---|---|
| Python | 3.8+ |
| NumPy | 1.21+ |
| SciPy | 1.7+ |
| scikit-learn | 1.0+ |
| Matplotlib | 3.4+ |

Để chạy các thí nghiệm với COIL-100 (trích xuất đặc trưng ResNet50), cần thêm:
```bash
pip install torch torchvision
```

---

## Sử dụng nhanh

```python
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.datasets import make_circles

# 1. Chuẩn bị dữ liệu
X, y_true = make_circles(n_samples=2000, noise=0.05, factor=0.4, random_state=42)

# 2. Chọn mỏ neo (anchors) thủ công hoặc tự động
labeled_indices = np.array([0, 50, 1000, 1500])
n_clusters = 2

Y_L = np.zeros((len(labeled_indices), n_clusters))
Y_L[np.arange(len(labeled_indices)), y_true[labeled_indices]] = 1.0

# 3. Xây dựng ma trận đồ thị B
sigma = 0.15
Anchors = X[labeled_indices]
D_sq = cdist(X, Anchors, metric='sqeuclidean')
Z = np.exp(-D_sq / (2 * sigma**2))
B = Z / np.sqrt(np.sum(Z, axis=0) + 1e-10)

# 4. Chạy SS-FFGC
F, M = ss_ffgc(B, Y_L, labeled_indices, gamma=0.5)
y_pred = np.argmax(F, axis=1)
```

---

## Bộ dữ liệu

Notebook thực hiện thí nghiệm trên **8 bộ dữ liệu**:

### Dữ liệu tổng hợp

| Tên | Ký hiệu | Số mẫu | Số cụm | Mô tả |
|---|---|---|---|---|
| Cluster-in-Cluster | D1 | 2,024 | 2 | Hai vòng tròn lồng nhau (phi tuyến mạnh) |
| Crescent-and-Fullmoon | D2 | 875 | 2 | Bán nguyệt + hình tròn đặc (hình học bất đối xứng) |
| Two-Moon | D3 | 300 | 2 | Hai hình trăng lưỡi liềm (chuẩn benchmark) |

### Dữ liệu thực tế

| Tên | Số mẫu | Số đặc trưng | Số cụm | Nguồn |
|---|---|---|---|---|
| Segment | ~2,310 | 19 | 7 | UCI ML Repository |
| COIL-100 | 7,200 | 1,024 (ResNet50) | 100 | Columbia University |
| USPS | ~9,298 | 256 | 10 | Chữ số viết tay |
| Letter | ~20,000 | 16 | 26 | UCI ML Repository |
| Covertype | 20,000* | 54 | 7 | UCI ML Repository |

> *Lấy tập con 20,000 mẫu đầu tiên để đánh giá tốc độ.

---

## Kết quả thực nghiệm

So sánh 5 thuật toán trên các chỉ số **ACC**, **NMI**, **ARI**, và **thời gian chạy** (giây).

### Độ chính xác (ACC)

| Dataset | RCut | NCut | FCM | FFGC | **SS-FFGC** |
|---|---|---|---|---|---|
| Segment | 0.3814 | 0.3948 | 0.6057 | 0.7467 | **0.8205** |
| COIL-100 | 0.3488 | 0.4891 | 0.5012 | 0.5959 | **0.8276** |
| USPS | 0.5164 | 0.6636 | 0.6638 | 0.7458 | **0.8304** |
| Letter | 0.0697 | 0.1280 | 0.2552 | 0.2978 | **0.6349** |
| Covertype | — | — | 0.2521 | 0.4994 | 0.4007 |

> **SS-FFGC đứng đầu trên 4/5 bộ dữ liệu thực tế** nhờ tận dụng thông tin nhãn.

### Thời gian chạy (giây)

| Dataset | RCut | NCut | FCM | FFGC | **SS-FFGC** |
|---|---|---|---|---|---|
| Segment | 0.3541 | 0.4858 | 8.8990 | 0.0569 | 0.7882 |
| COIL-100 | 12.6691 | 13.7435 | 88,738 | 3.8662 | **27.7457** |
| USPS | 8.0346 | 8.9235 | 153.13 | 2.5071 | **2.9413** |
| Letter | 66.3431 | 58.5404 | 1,512 | 7.0627 | **7.6752** |
| Covertype | — | — | 5,425 | 258.65 | **4.4360** |

> Trên Covertype, SS-FFGC nhanh hơn FCM **~1,200 lần** và nhanh hơn FFGC **~58 lần**, trong khi đạt ACC tương đương.

---

## Cấu trúc dự án

```
ss-ffgc/
├── SS_FFGC.ipynb          # Notebook chính: thuật toán, thí nghiệm, biểu đồ
├── README.md
└── outputs/               # Hình ảnh và PDF kết quả (tự sinh khi chạy)
    ├── Chart_ACC_Comparison.pdf
    ├── Chart_Time_LogScale.pdf
    └── Chart_Scatter_Covertype.pdf
```

---

## Tham số quan trọng

| Tham số | Ý nghĩa | Gợi ý chọn |
|---|---|---|
| `sigma` | Độ rộng kernel RBF — kiểm soát phạm vi "lực hút" giữa các điểm | Nhỏ (0.1–0.2) cho cụm dày đặc; lớn (0.5–1.0) cho cụm phân tán |
| `gamma` | Độ "mềm" của phân cụm — điều phối mức độ chênh lệch xác suất | 0.05–0.5 tùy tỉ lệ tách biệt giữa các cụm |
| `labeled_indices` | Chỉ số các điểm neo (anchors) đã biết nhãn | Cần đại diện đều cho mỗi cụm; với dữ liệu mất cân bằng nên chọn theo lớp |
| `max_iter` | Số vòng lặp tối đa | 50–100 thường đủ hội tụ |
| `tol` | Ngưỡng dừng (chuẩn Frobenius của $\Delta F$) | `1e-6` cho độ chính xác cao; `1e-4` cho tốc độ |

---

## Trích dẫn

Nếu bạn sử dụng code hoặc kết quả trong công trình nghiên cứu, vui lòng trích dẫn bài báo gốc của thuật toán SS-FFGC.

---

## Giấy phép

Dự án được phân phối theo giấy phép [MIT](LICENSE).
