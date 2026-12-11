<div align="center">

# ViviSearch
### Vietnamese Semantic Video Search System

**Tìm kiếm cảnh trong video bằng mô tả ngôn ngữ tự nhiên tiếng Việt**

[![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![CLIP](https://img.shields.io/badge/AI-CLIP%20ViT--B%2F32-555555)](https://huggingface.co/openai/clip-vit-base-patch32)
[![Milvus](https://img.shields.io/badge/Milvus-2.6.0-00A1EA)](https://milvus.io/)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-4169E1?logo=postgresql&logoColor=white)](https://www.postgresql.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)

**HTTA Legends · AI Challenge 2025 — TP. Hồ Chí Minh**

[Video demo](#video-demo) · [Kiến trúc](#3-kien-truc-he-thong) · [Kết quả](#7-ket-qua-thuc-nghiem) · [Cài đặt](#9-cai-dat-va-khoi-chay)

</div>

<a id="video-demo"></a>
## Video demo

<div align="center">

[![ViviSearch — Xem video demo trên YouTube](https://img.youtube.com/vi/nWbh9e9vTbM/hqdefault.jpg)](https://www.youtube.com/watch?v=nWbh9e9vTbM)

[![Watch demo](https://img.shields.io/badge/YouTube-Xem%20video%20demo-FF0000?logo=youtube&logoColor=white)](https://www.youtube.com/watch?v=nWbh9e9vTbM)

*Nhấn vào ảnh hoặc nút để mở video giới thiệu dự án.*

</div>

---

## 1. Giới thiệu dự án

### 1.1. Bài toán thực tế

Khi cần tìm một cảnh trong hàng trăm video, người dùng có thể nhớ nội dung hình ảnh nhưng không biết tên tệp, tiêu đề hay thời điểm cảnh đó xuất hiện. Ví dụ, người dùng muốn tìm cảnh **“con tôm nướng”**. Nếu tiêu đề video chỉ là tên một chương trình ẩm thực, tìm kiếm theo từ khóa trong tiêu đề có thể bỏ sót cảnh cần tìm.

ViviSearch giải quyết bài toán này bằng **tìm kiếm theo ngữ nghĩa (Semantic Search)**: so sánh nội dung của truy vấn với nội dung hình ảnh trong video, thay vì chỉ so sánh chuỗi ký tự.

Dự án được nhóm HTTA Legends phát triển trong khuôn khổ AI Challenge 2025, tập trung vào bài toán **Textual Known-Item Search (Textual-KIS)** — tìm lại video hoặc cảnh quay dựa trên mô tả bằng văn bản.

### 1.2. Giải pháp

Hệ thống sử dụng mô hình CLIP đã được huấn luyện trước để biểu diễn văn bản và hình ảnh trong cùng một không gian vector. Các khung hình đại diện (keyframe) được lập chỉ mục trong Milvus; PostgreSQL lưu thông tin liên kết giữa vector, khung hình và video gốc.

Người dùng chỉ cần nhập câu mô tả bằng tiếng Việt. Hệ thống dịch câu truy vấn, mã hóa thành vector, tìm các keyframe tương đồng rồi trả về video, hình ảnh đại diện và khoảng thời gian để người dùng kiểm tra.

| | Tìm kiếm truyền thống | ViviSearch |
|---|---|---|
| Đầu vào | Từ khóa, tên tệp, tiêu đề | Mô tả nội dung bằng tiếng Việt |
| Dữ liệu tìm kiếm | Văn bản, metadata | Embedding của keyframe |
| Cách so khớp | Từ khóa | Độ tương đồng cosine |
| Đầu ra | Danh sách tệp hoặc video | Video, frame đại diện, khoảng thời gian |

### 1.3. Phạm vi

Phiên bản hiện tại tập trung vào truy vấn văn bản tiếng Việt để tìm nội dung hình ảnh trong video. Đây là một ứng dụng AI truy xuất thông tin, không phải chatbot sinh văn bản hay hệ thống nhận dạng âm thanh.

## 2. Chức năng chính

| Chức năng | Mô tả |
|---|---|
| Vietnamese text search | Nhập truy vấn tiếng Việt và dịch tự động sang tiếng Anh. |
| Cross-modal retrieval | Sử dụng CLIP để tìm hình ảnh phù hợp với mô tả văn bản. |
| Vector search | Truy vấn embedding bằng Milvus và Cosine Similarity. |
| Video retrieval | Truy xuất video gốc và metadata theo ID của vector. |
| Temporal grouping | Gom các frame gần nhau thành khoảng thời gian xuất hiện. |
| Keyframe preview | Hiển thị khung hình đại diện, frame index và thời gian. |
| Search configuration | Tùy chỉnh Top-K và ba chế độ Fast, Balanced, Accurate. |
| Multi-batch data lookup | Tra cứu file keyframe và CSV mapping từ hai batch dữ liệu. |

Giao diện Streamlit hiển thị bảng tổng hợp kết quả, các video có thể phát nếu file tồn tại và tối đa bốn ảnh đại diện cho mỗi video. Bộ chọn batch đã có trên giao diện nhưng chưa được nối với điều kiện lọc của truy vấn.

<a id="3-kien-truc-he-thong"></a>
## 3. Kiến trúc hệ thống

ViviSearch tách quá trình xử lý thành hai pipeline: **Offline Indexing** để chuẩn bị dữ liệu trước và **Online Retrieval** để phục vụ truy vấn của người dùng.

```mermaid
flowchart TB
    subgraph OFF[OFFLINE - Data Indexing]
        A[Video MP4, keyframe JPG, CSV mapping] --> B[Data ingestion]
        B --> C[CLIP Image Encoder]
        C --> D[Image embedding 512D]
        D --> V[(Milvus)]
        B --> P[(PostgreSQL)]
        V -. Milvus ID .-> P
        J[Metadata JSON] --> P
    end
    subgraph ON[ONLINE - Semantic Retrieval]
        Q[Truy vấn tiếng Việt] --> T[Dịch VI sang EN]
        T --> E[CLIP Text Encoder]
        E --> S[Vector similarity search]
        S --> M[SQL metadata lookup]
        M --> G[Temporal grouping]
        G --> K[Keyframe lookup]
        K --> R[Streamlit: Video, frame, timestamp]
    end
    V --> S
    P --> M
    A --> K
```

### Vai trò từng lớp

| Lớp | Trách nhiệm | Mã nguồn |
|---|---|---|
| Presentation | Nhận truy vấn, hiển thị kết quả | [`app.py`](app.py) |
| Search service | Điều phối vector search, SQL lookup, gom kết quả | [`app_code/search.py`](app_code/search.py) |
| AI & utilities | CLIP inference, xử lý timestamp, ánh xạ keyframe | [`app_code/helpers.py`](app_code/helpers.py) |
| Configuration | Kết nối DB, đường dẫn dữ liệu, CPU/CUDA | [`app_code/config.py`](app_code/config.py) |
| Data ingestion | Nạp metadata, sinh embedding, lập chỉ mục | [`load_data.ipynb`](app_code/load_data.ipynb), [`Textual-KIS.ipynb`](Textual-KIS.ipynb) |
| Infrastructure | Milvus và các dịch vụ phụ trợ | [`docker-compose_attu.yml`](docker-compose_attu.yml) |

## 4. Offline Pipeline — Xử lý và lập chỉ mục dữ liệu

### 4.1. Dữ liệu đầu vào

Pipeline sử dụng video, keyframe đã được chuẩn bị, CSV mapping và metadata JSON từ bộ dữ liệu của dự án. Notebook đọc các ảnh keyframe có sẵn thay vì yêu cầu mã hóa lại mọi frame khi người dùng tìm kiếm.

| Loại dữ liệu | Vai trò |
|---|---|
| `Videos/` | Các video MP4 gốc dùng để phát lại. |
| `Keyframes/` | Ảnh đại diện của các thời điểm trong video. |
| `map-keyframes/` | CSV gồm `n`, `frame_idx`, `pts_time`, `fps` để ánh xạ ảnh và thời gian video. |
| `media-info/` | JSON chứa tiêu đề, mô tả, từ khóa và thông tin nguồn của video. |

### 4.2. Trích xuất đặc trưng bằng CLIP

CLIP (Contrastive Language–Image Pre-training) có hai encoder: Image Encoder nhận hình ảnh và Text Encoder nhận văn bản. Hai encoder đưa dữ liệu về cùng một không gian biểu diễn, cho phép so sánh văn bản với hình ảnh.

ViviSearch sử dụng checkpoint [`openai/clip-vit-base-patch32`](https://huggingface.co/openai/clip-vit-base-patch32). Mỗi ảnh keyframe được xử lý bằng `CLIPProcessor`, sau đó đi qua `get_image_features()` để tạo vector 512 chiều. Các vector này được tính trước và lưu vào Milvus để tránh chạy Image Encoder trên toàn bộ dữ liệu ở mỗi lần tìm kiếm.

```mermaid
flowchart LR
    I[Ảnh keyframe] --> IE[CLIP Image Encoder]
    T[Mô tả văn bản] --> TE[CLIP Text Encoder]
    IE --> IV[Image vector 512D]
    TE --> TV[Text vector 512D]
    IV --> C[Cosine similarity]
    TV --> C
```

Dự án sử dụng **pretrained model inference**, không huấn luyện hoặc fine-tune CLIP từ đầu. Ứng dụng lựa chọn GPU CUDA nếu có, nếu không chạy CPU.

### 4.3. Lưu embedding và metadata

Mỗi keyframe sau khi được mã hóa sẽ được chèn vào collection `text_image_video_collection` của Milvus. Milvus trả về ID tự sinh; pipeline lưu ID đó cùng đường dẫn video, chỉ số frame, FPS và timestamp vào PostgreSQL.

```mermaid
sequenceDiagram
    participant N as Indexing notebook
    participant C as CLIP
    participant M as Milvus
    participant P as PostgreSQL
    N->>P: Tạo hoặc lấy video ID
    N->>C: Mã hóa keyframe
    C-->>N: Embedding 512D
    N->>M: Insert vector và frame_path
    M-->>N: milvus_id
    N->>P: Insert frame mapping với milvus_id
```

Notebook [`Textual-KIS.ipynb`](Textual-KIS.ipynb) còn thử nghiệm lập chỉ mục tăng dần: kiểm tra đường dẫn frame trong PostgreSQL và bỏ qua các frame đã tồn tại. Cách này giúp giảm mã hóa lại dữ liệu, dù chưa bảo đảm giao dịch nguyên tử giữa hai hệ lưu trữ.

## 5. Online Pipeline — Tìm kiếm theo ngữ nghĩa

### Bước 1 — Xử lý truy vấn

Người dùng nhập câu mô tả vào Streamlit. Vì pipeline được thiết kế để dùng truy vấn tiếng Anh với checkpoint CLIP, `GoogleTranslator` trong thư viện `deep-translator` thực hiện bước dịch tiếng Việt sang tiếng Anh.

Ví dụ: `con Tôm nướng` → `grilled shrimp`.

### Bước 2 — Tạo embedding truy vấn

`encode_text()` trong `app_code/helpers.py` sử dụng CLIP Text Encoder để tạo vector 512 chiều và chuẩn hóa L2. Truy vấn được giới hạn theo chiều dài đầu vào của model (77 token, bao gồm token đặc biệt).

### Bước 3 — Vector similarity search

Milvus so sánh vector truy vấn với các vector keyframe đã lưu bằng cosine similarity:

$$\operatorname{cosine}(q,v)=\frac{q\cdot v}{\lVert q\rVert_2\lVert v\rVert_2}$$

Trong đó `q` là vector truy vấn, `v` là vector keyframe. Điểm tương đồng càng cao thì hai vector càng gần nhau về hướng trong không gian embedding. Điểm cao không bảo đảm cảnh quay hoàn toàn đúng với mọi chi tiết của câu mô tả.

| Chế độ | Tham số `ef` | Số ứng viên vector yêu cầu |
|---|---:|---:|
| Fast | 16 | K |
| Balanced | 64 | 3K |
| Accurate | 128 | 5K |

Ví dụ với K = 20, hệ thống yêu cầu lần lượt 20, 60 hoặc 100 ứng viên. Đây là cấu hình trong mã nguồn, không phải kết quả đo tốc độ hoặc độ chính xác. Hiệu lực của `ef` phụ thuộc loại index Milvus; cấu hình index thực tế cần được kiểm tra khi triển khai. Số video cuối cùng có thể khác K sau khi gom nhóm.

### Bước 4 — Truy xuất video và metadata

Kết quả Milvus cung cấp ID của các vector ứng viên. Ứng dụng dùng một truy vấn JOIN trong PostgreSQL để lấy thông tin video và thời điểm của những frame liên quan:

```sql
SELECT v.video_path, v.title, fm.frame_idx, fm.pts_time
FROM frame_mappings fm
JOIN videos v ON fm.video_id = v.id
WHERE fm.milvus_id = ANY(%s);
```

Việc truy xuất theo danh sách ID giảm số lần gọi cơ sở dữ liệu so với truy vấn từng frame. Pipeline hiện chưa giữ điểm cosine và thứ hạng gốc xuyên suốt bước gom nhóm.

### Bước 5 — Gom frame theo thời gian

Thay vì chỉ trả về nhiều ảnh rời rạc, `group_timestamps()` nhóm các frame thuộc cùng video dựa trên thời gian xuất hiện:

- Sắp xếp các frame theo `pts_time`.
- Gom các frame liên tiếp nếu chênh lệch timestamp không vượt quá 15 giây.
- Mở rộng khoảng thời gian thêm 5 giây ở mỗi đầu; thời điểm bắt đầu không nhỏ hơn 0.
- Bảo đảm mỗi khoảng dài tối thiểu 5 giây.
- Tìm keyframe gần trung điểm của khoảng bằng CSV mapping.

Ví dụ minh họa: các frame tương đồng ở giây 60, 65, 72 được gom thành khoảng 55–77 giây. Frame ở giây 110 sẽ thuộc nhóm khác. Đây là quy tắc hậu xử lý, không phải mô hình temporal localization học từ dữ liệu.

### Bước 6 — Hiển thị kết quả

Streamlit hiển thị video, frame index, ảnh keyframe đại diện và khoảng thời gian liên quan. Người dùng có thể xem lại cảnh để xác nhận kết quả.

## 6. Thiết kế cơ sở dữ liệu

### 6.1. Vì sao sử dụng cả Milvus và PostgreSQL?

Milvus đảm nhận tìm kiếm tương đồng giữa các vector nhiều chiều. PostgreSQL quản lý dữ liệu có cấu trúc và quan hệ giữa video với các frame. Việc tách hai nhiệm vụ cho phép ứng dụng sử dụng thế mạnh của từng hệ lưu trữ.

| Kho dữ liệu | Thành phần | Vai trò |
|---|---|---|
| Milvus | `text_image_video_collection` | ID tự sinh, vector 512 chiều, trường động `frame_path` khi ingest. |
| PostgreSQL | `videos` | Danh sách video, đường dẫn, tiêu đề, mô tả. |
| PostgreSQL | `frame_mappings` | Video ID, frame index, đường dẫn, PTS, FPS, Milvus ID. |
| PostgreSQL | `media_info` | Metadata bổ sung từ JSON: tiêu đề, mô tả, từ khóa, ngày đăng, thời lượng, URL. |

```mermaid
erDiagram
    VIDEOS ||--o{ FRAME_MAPPINGS : contains
    VIDEOS ||--o| MEDIA_INFO : describes
    VIDEOS {
        int id PK
        string video_path UK
        string title
        string description
    }
    FRAME_MAPPINGS {
        int frame_id PK
        int video_id FK
        string frame_path UK
        float pts_time
        int frame_idx
        int fps
        bigint milvus_id
    }
    MEDIA_INFO {
        int id PK
        string title
        string description
        string keywords
        string publish_date
        int length
        string watch_url
    }
```

`frame_mappings.milvus_id` là khóa liên kết logic với ID của vector trong Milvus, không phải foreign key SQL tới một bảng Milvus. `media_info` phục vụ lưu trữ metadata và thử nghiệm hybrid search; ứng dụng chính chưa dùng bảng này để xếp hạng.

<a id="7-ket-qua-thuc-nghiem"></a>
## 7. Kết quả thực nghiệm

### 7.1. Quy mô dữ liệu đã ghi nhận

| Chỉ tiêu | Kết quả | Bằng chứng |
|---|---:|---|
| Bản ghi vector Milvus | **177.321** | [`Textual-KIS.ipynb`](Textual-KIS.ipynb) |
| Bản ghi vector tại một lần chạy khác | 97.731 | [`load_data.ipynb`](app_code/load_data.ipynb) |
| Video trong PostgreSQL | **873** | [`Create_posget.ipynb`](app_code/Create_posget.ipynb) |
| Metadata video trong `media_info` | 873 | [`Create_posget.ipynb`](app_code/Create_posget.ipynb) |
| Metadata không khớp ID video | 0 | [`Create_posget.ipynb`](app_code/Create_posget.ipynb) |
| Kích thước embedding | 512 chiều | CLIP và schema Milvus |

> Các số liệu trên được trích từ output đã lưu của notebook, có thể thuộc các thời điểm khác nhau. Không nên hiểu đây là số liệu database hiện tại, số vector duy nhất hoặc độ chính xác của hệ thống.

### 7.2. Ví dụ truy vấn thực tế từ notebook

**Truy vấn:** `con Tôm nướng`  
**Bản dịch:** `grilled shrimp`  
**Top-K:** 20

Một phần kết quả đã lưu trong [`Textual-KIS.ipynb`](Textual-KIS.ipynb):

| Video ID | Frame index | Khoảng thời gian | Tệp keyframe |
|---|---:|---|---|
| L26_V459 | 6144 | 4:00 – 4:10 | `131.jpg` |
| L26_V316 | 4442 | 2:52 – 3:04 | `100.jpg` |
| L26_V316 | 5079 | 3:18 – 3:29 | `115.jpg` |
| L26_V137 | 4805 | 3:07 – 3:17 | `090.jpg` |
| L26_V137 | 5760 | 3:45 – 3:55 | `108.jpg` |

Ví dụ cho thấy pipeline có thể trả về nhiều khoảng thời gian trong một video, thay vì chỉ tên video. Đây là kết quả truy xuất đã ghi nhận, chưa được đối chiếu với nhãn ground truth để khẳng định tất cả cảnh đều chính xác.

### 7.3. Thử nghiệm Hybrid Search

Notebook `Textual-KIS.ipynb` thử kết hợp điểm tương đồng CLIP từ keyframe, điểm tương đồng embedding metadata và BM25. Ý tưởng là tận dụng thêm thông tin văn bản như tiêu đề, mô tả và từ khóa khi tìm kiếm.

Thử nghiệm này chưa hoàn thiện (output còn lỗi `NameError`) và chưa được tích hợp vào `app.py`. Do đó, kết quả của ứng dụng chính vẫn dựa trên CLIP và Milvus. Chưa có đánh giá Recall@K, MRR, nDCG hoặc benchmark độ trễ đủ để so sánh các phương pháp.

## 8. Cấu trúc repository và công nghệ

```text
ViviSearch-Semantic-Search-System/
├── app.py                       # Entry point: giao diện Streamlit
├── app_code/                    # Các module của ứng dụng chính
│   ├── __init__.py
│   ├── config.py                # DB, data paths, device
│   ├── helpers.py               # CLIP encoding, CSV, timestamp, keyframe
│   ├── search.py                # Vector search và metadata retrieval
│   ├── load_data.ipynb          # Indexing và kiểm thử truy vấn
│   └── Create_posget.ipynb      # PostgreSQL schema và nhập metadata
├── code/                        # Phiên bản mã nguồn trước đó
│   ├── app.py
│   ├── config.py
│   ├── helpers.py
│   ├── search.py
│   ├── load_data.ipynb
│   └── Create_posget.ipynb
├── Textual-KIS.ipynb            # Indexing tăng dần và hybrid search thử nghiệm
├── test.ipynb                   # Kiểm tra CLIP và Milvus
├── docker-compose_attu.yml      # Milvus, etcd, MinIO, Attu
├── requirements.txt            # Python dependencies
├── yeucau.txt                   # Danh sách dependencies cũ
├── note_to_run_app.txt          # Ghi chú vận hành cũ
├── test.txt
├── .gitignore
└── README.md
```

**Luồng gọi module:** `app.py` → `app_code/search.py` → `app_code/helpers.py` + `app_code/config.py`.

| Nhóm | Công nghệ |
|---|---|
| AI & Deep Learning | CLIP ViT-B/32, PyTorch, Hugging Face Transformers |
| NLP | Deep Translator — GoogleTranslator |
| Search | Milvus 2.6.0, PyMilvus, Cosine Similarity |
| Database | PostgreSQL, psycopg2 |
| Data Processing | Pandas, Pillow, CSV, JSON |
| Web UI | Streamlit |
| Infrastructure | Docker Compose, etcd, MinIO, Attu |
| Research | Jupyter Notebook, BM25 (thử nghiệm) |

<a id="9-cai-dat-va-khoi-chay"></a>
## 9. Cài đặt và khởi chạy

### 9.1. Yêu cầu môi trường

- Python và Git.
- Docker Desktop hoặc Docker Engine với Docker Compose.
- PostgreSQL đang hoạt động và database `video_db`.
- Dữ liệu video, keyframe, CSV mapping và metadata JSON nếu cần.
- Internet để tải CLIP lần đầu và dịch truy vấn; có thể dùng model cache hoặc model local cho inference.

> **Lưu ý:** Repository chưa đóng gói dataset, bản sao database hay vector index. Chỉ clone repo và chạy Streamlit sẽ chưa đủ để tìm kiếm dữ liệu thực. Hướng dẫn dưới đây mô tả các bước cần chuẩn bị, chưa được xác nhận bằng một lần triển khai mới.

### 9.2. Clone repository và cài dependencies

```bash
git clone https://github.com/taiiswibu/ViviSearch-Semantic-Search-System.git
cd ViviSearch-Semantic-Search-System
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux/macOS:

```bash
source .venv/bin/activate
```

```bash
python -m pip install -r requirements.txt
```

### 9.3. Khởi chạy Milvus

```bash
docker compose -f docker-compose_attu.yml up -d
docker compose -f docker-compose_attu.yml ps
```

| Dịch vụ | Địa chỉ local |
|---|---|
| Milvus | `localhost:19530` |
| Milvus health | `http://localhost:9091/healthz` |
| Attu | `http://localhost:8000` |
| MinIO API | `localhost:9002` |
| MinIO Console | `http://localhost:9003` |
| PostgreSQL (khởi chạy riêng) | `localhost:5432` |

Docker Compose hiện quản lý Milvus, etcd, MinIO và Attu, **không bao gồm PostgreSQL**. Cần cài đặt hoặc khởi chạy PostgreSQL riêng. Không mở các dịch vụ với cấu hình mặc định ra Internet.

### 9.4. Chuẩn bị PostgreSQL và dữ liệu

Tạo database `video_db` bằng tài khoản PostgreSQL phù hợp. Có thể dùng schema tối thiểu sau thay cho cell tạo bảng trong notebook cũ đang có lỗi cú pháp:

```sql
CREATE TABLE IF NOT EXISTS videos (
    id SERIAL PRIMARY KEY,
    video_path VARCHAR(255) UNIQUE,
    title VARCHAR(255),
    description TEXT
);
CREATE TABLE IF NOT EXISTS frame_mappings (
    frame_id SERIAL PRIMARY KEY,
    video_id INTEGER REFERENCES videos(id),
    frame_path VARCHAR(255) UNIQUE,
    pts_time DOUBLE PRECISION,
    frame_idx INTEGER,
    fps INTEGER,
    milvus_id BIGINT
);
CREATE TABLE IF NOT EXISTS media_info (
    id INTEGER PRIMARY KEY REFERENCES videos(id) ON DELETE CASCADE,
    title TEXT NOT NULL,
    description TEXT,
    keywords TEXT,
    publish_date TEXT,
    length INTEGER,
    watch_url TEXT
);
```

Cấu trúc dataset tham khảo (nằm ngoài repo):

```text
data_batch1/
├── Videos/
│   └── videos_L26_a/L26_V459.mp4
├── Keyframes/
│   └── keyframes_L26/L26_V459/131.jpg
├── map-keyframes/
│   └── L26_V459.csv
└── media-info/
    └── L26_V459.json
```

Cập nhật `DB_PARAMS`, `CSV_DIRS`, `FRAME_DIRS` trong `app_code/config.py`; sửa các đường dẫn tương ứng trong notebook. Không sử dụng lại mật khẩu mẫu trong môi trường thật. Ứng dụng hiện có hỗ trợ biến môi trường `MODEL_DIR` cho cache CLIP; các cấu hình DB và đường dẫn dữ liệu chưa được chuyển hoàn toàn sang biến môi trường.

Tạo collection `text_image_video_collection` (vector 512 chiều, ID tự sinh, cosine), rồi sử dụng các cell indexing phù hợp trong `app_code/load_data.ipynb` hoặc `Textual-KIS.ipynb` để nạp embedding và metadata liên kết. Có thể cài Jupyter riêng để chạy notebook. Không chạy toàn bộ notebook một cách tự động: một số cell chứa thao tác `drop_collection` hoặc `TRUNCATE`, có thể làm mất dữ liệu. Nếu thử hybrid search, cần thêm `rank-bm25` và sửa các lỗi của notebook.

### 9.5. Chạy ứng dụng

Sau khi Milvus, PostgreSQL và dữ liệu đã sẵn sàng, chạy từ thư mục gốc:

```bash
streamlit run app.py
```

Mở `http://localhost:8501`, nhập truy vấn tiếng Việt, chọn chế độ tìm kiếm và kiểm tra kết quả. Có thể sử dụng Attu để kiểm tra collection và số lượng vector.

### 9.6. Hạ tầng triển khai

Theo tài liệu dự án ban đầu, nhóm đã sử dụng Google Cloud Compute Engine trên Ubuntu với 8 vCPU, RAM 32 GB và lưu trữ 250 GB SSD cùng 280 GB HDD. Thông tin này mô tả môi trường triển khai lịch sử, không xác nhận VM hoặc dịch vụ cloud vẫn đang hoạt động.

## 10. Giá trị ứng dụng và hướng phát triển

Kiến trúc ViviSearch có thể được mở rộng thành công cụ tra cứu kho video đào tạo, nội dung truyền thông, hình ảnh sản phẩm hoặc thư viện đa phương tiện nội bộ. Thay vì xem toàn bộ video, người dùng có thể tìm các ứng viên theo nội dung và kiểm tra cảnh liên quan.

Các hướng phát triển tiếp theo:

- Chuẩn hóa cấu hình bằng biến môi trường, đóng gói PostgreSQL và dataset demo nhỏ để tái lập dễ dàng.
- Bảo toàn similarity score, xếp hạng kết quả theo độ liên quan và sửa bộ lọc batch.
- Hoàn thiện hybrid search, kiểm tra đồng bộ giữa Milvus và PostgreSQL, tối ưu indexing theo batch.
- Đánh giá Recall@K, MRR, nDCG và độ trễ trên tập truy vấn có ground truth.
- Mở rộng truy vấn bằng ảnh, OCR, phụ đề hoặc transcript và tích hợp lớp retrieval cho RAG nếu bài toán cần sinh câu trả lời.

Những nội dung trên là định hướng mở rộng, không phải tính năng đã được triển khai trong ứng dụng chính.

## 11. Nhóm phát triển

**HTTA Legends — AI Challenge 2025**

| Thành viên | Vai trò theo phân công của nhóm |
|---|---|
| Võ Văn Tài | Team Leader / Data Engineer — hạ tầng GCP, pipeline dữ liệu, tích hợp CLIP–Milvus, giao diện. |
| Nguyễn Hoàng Ân | NLP Engineer — xử lý và dịch truy vấn. |
| Phan Nguyễn Vũ Huy | Vision Engineer — embedding và truy xuất nội dung hình ảnh/video. |
| Huỳnh Chí Phi Thuận | Backend Engineer — cơ sở dữ liệu metadata, lưu trữ và tích hợp vector. |

Dự án là sản phẩm nhóm; các vai trò trên dựa trên phân công được ghi trong README ban đầu.

**Liên hệ trưởng nhóm:** [GitHub — taiiswibu](https://github.com/taiiswibu) · [Portfolio](https://vovantai369.netlify.app/vi)

## 12. Tài liệu tham khảo

- [AI Challenge — TP. Hồ Chí Minh](https://aichallenge.hochiminhcity.gov.vn/)
- [CLIP — Learning Transferable Visual Models From Natural Language Supervision (Radford et al., 2021)](https://arxiv.org/abs/2103.00020)
- [CLIP ViT-B/32 — Hugging Face](https://huggingface.co/openai/clip-vit-base-patch32)
- [Milvus Documentation](https://milvus.io/docs)
- [PostgreSQL Documentation](https://www.postgresql.org/docs/)
- [Streamlit Documentation](https://docs.streamlit.io/)

---

<div align="center">

**ViviSearch — From natural language to relevant video moments.**

</div>
