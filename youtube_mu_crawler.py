"""
youtube_mu_crawler.py
─────────────────────
Crawl comment MU từ YouTube (VN + EN), hỗ trợ:
  - Multi-threading (1 thread / API key)
  - Tự động failover khi 1 key hết quota
  - Validate key trước khi chạy
  - Thread-safe writer (không trùng dòng)
  - Lọc text đã có trong combined_dataset_merged_v1_final.csv
  - Crawl kênh tiếng Anh → tự động dịch sang tiếng Việt (Gemini API)

Cài đặt:
    pip install requests pandas tqdm python-dotenv langdetect

Cấu hình .env:
    YOUTUBE_API_KEY=key1,key2
    GEMINI_API_KEY=your_gemini_key

Chạy:
    python youtube_mu_crawler.py            # chạy hôm nay
    python youtube_mu_crawler.py --stats    # thống kê
    python youtube_mu_crawler.py --force    # chạy lại dù đã chạy hôm nay
"""

import os, re, csv, time, json, hashlib, logging, argparse
from datetime import datetime, date
from pathlib import Path
from threading import Lock, Event
from queue import Queue, Empty
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv

try:
    from langdetect import detect as lang_detect, LangDetectException
    LANGDETECT_AVAILABLE = True
except ImportError:
    LANGDETECT_AVAILABLE = False

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("yt_crawl.log", encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger(__name__)

if not LANGDETECT_AVAILABLE:
    log.warning("⚠️  langdetect chưa cài → kênh EN sẽ bị bỏ qua. "
                "Chạy: pip install langdetect")

# ─── Config ──────────────────────────────────────────────────────────────────

# Hỗ trợ nhiều key: YOUTUBE_API_KEY=key1,key2 hoặc dạng [key1, key2]
_raw = os.getenv("YOUTUBE_API_KEY", "").strip().strip("[]").replace("'", "").replace('"', "")
API_KEYS: list[str] = [k.strip() for k in _raw.split(",") if k.strip()]

OUTPUT_DIR       = Path("mu_comments")
OUTPUT_FILE      = OUTPUT_DIR / "mu_youtube_comments_new_v2.csv"
STATE_FILE       = OUTPUT_DIR / "crawler_state.json"
TARGET           = 100_000
SLEEP            = 0.3
EXISTING_DATASET = OUTPUT_DIR / "combined_dataset_merged_v1_final.csv"

# quota 10,000 units/ngày/key: search=100u/call, playlist=1u/call, comments=1u/call
DAILY_SEARCH_BUDGET  = 5000   # 200 results/query = 4 pages × 100u → ~12 queries/key
DAILY_CHANNEL_BUDGET = 1000   # 24 channels × vài page playlist
DAILY_COMMENT_BUDGET = 3500   # phần còn lại cho crawl comments

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_AVAILABLE = bool(GEMINI_API_KEY) and LANGDETECT_AVAILABLE

# ─── Từ khoá tìm kiếm ────────────────────────────────────────────────────────
SEARCH_QUERIES = [
    # Tên đội / biệt danh
    "Manchester United", "MU bóng đá", "Quỷ đỏ", "Man đần", "Mờ u", "Mờ ngu",
    "Ra hang", "Gáy lên", "Rùa đỏ", "Red devils Việt Nam",
    "Nhà hát của những giấc mơ", "Nhà hát của những tiếng cười",
    # Cầu thủ / HLV
    "Ruben Amorim", "Amorim Manchester United", "Amorim-ball",
    "Garnacho MU", "Mainoo MU", "Hojlund MU", "Rashford MU",
    "Bruno Fernandes MU", "Onana MU", "Maguire MU",
    "Sir Jim Ratcliffe INEOS MU", "Carrick MU", "Bệu MU",
    # Giải đấu / mùa giải
    "Manchester United Premier League 2025 2026",
    "Manchester United Champions League 2026",
    "Manchester United FA Cup 2026",
    "Manchester United Europa League 2026",
    "quỷ đỏ tái thiết bóng đá 2026",
    "MU chuyển nhượng 2026", "MU mùa giải 2026",
    # Từ khoá VN đặc trưng
    "sezko", "đại kình địch MU", "top 3 MU",
    "BĐTV Manchester United 2026", "90phut Manchester United 2026",
    "highlight Manchester United 2026",
    "phân tích chiến thuật Manchester United",
    "bình luận Manchester United",
]

# ─── Kênh YouTube VN chuyên bóng đá ─────────────────────────────────────────
YT_CHANNELS = [
    # ── Kênh MU / Fan club ───────────────────────────────────────────────────
    "UCdcQkNimr7G0tsxm8hqSTbg",  # Fan Quỷ đỏ
    "UCtowbSVJlDLjgs-5qsznSTA",  # Trạm Quỷ đỏ
    "UCot_nl1TX0ONIw2Szsh8YvQ",  # Táoport

    # ── Kênh bóng đá lớn VN ──────────────────────────────────────────────────
    "UC2DGk3qvpPNzlFgkctbRCRA",  # Bóng Đá FPT
    "UCsj8upr8PkFdNPuV-D0a9_g",  # Next Sports / VTVCab
    "UCbxWTKqVmD_AMeOIcKFhQ3Q",  # TV360 Sport
    "UCBAai6Tz209ukZrjqlrUalw",  # Kplus Sports
    "UCRu99A63YYmGR_7InF7fHVA",  # Tạp chí bóng đá
    "UC10Zxnex6rlb_ymE9RtbUhA",  # Random Football
    "UCnLde8n5QeuqzHQthleEBtQ",  # Check var bóng đá

    # ── BLV / Bình luận viên ─────────────────────────────────────────────────
    "UCQqSJr6WYH0Bq7mrlFhzWDw",  # BLV AQ (Anh Quân)
    "UCWd8ZLqJMyMaQTnndylP9lg",  # BLV Anh Quân News
    "UCqg47f7v_N0wE87R8pGz9Qg",  # Tuyền Văn Hóa
    "UCDObyVn2iOndw3Uex4F3vdw",  # Vũ Phở Bóng Đá

    # ── Phân tích chiến thuật / câu chuyện ───────────────────────────────────
    "UC5m_N20XvKIn3_XpWkOasYQ",  # Góc Khán Đài (Tactical)
    "UC9b6S9T_y7L_74vC8D3n-gA",  # Cảm Bóng Đá (Story)

    # ── Kênh tổng hợp bóng đá VN khác ────────────────────────────────────────
    "UCYPdBHgFBkBNsKSaYMZjRcQ",  # BĐTV - Bóng Đá TV
    "UCLMiDgBEXRASAYGaqSSi7wQ",  # 90Phut.vn
    "UCMFbIfcOm1XZ5zqCDMiT1Yg",  # Bongda24h
    "UC-9-kyTW8ZkZNDHQJ6FgpwQ",  # Bóng Đá Việt (tổng hợp)
    "UCO_gBdHekCKDG6SxBiq1V0A",  # Fansport VN
    "UCyMuFQzgqbMaQBCHxQMxYhA",  # Thể Thao 247
    "UCkkJBRVpC5bJpqzPX12pJtQ",  # Sporty
    "UC1kPZgcDMpqIkHnUTtKZMpg",  # Bóng Đá Plus
]

# ─── Kênh tiếng Anh (comment sẽ được dịch sang tiếng Việt) ──────────────────
YT_CHANNELS_EN = [
    "UCkIimWZ9gBJRamKF0rmPU8w",  # Manchester United Official
    "UCuHPU1QMiO-5LoKA_dZEEHA",  # Sky Sports Premier League
    "UCqZQlzSHbVJrwrn5XvzrzcA",  # ESPN FC
    "UCTKme5xn-_3wK4NBVHGB3Rw",  # Manchester United Fan Channel (MUFC)
    "UC6oF8mQWxHvQiNKVGSGbNmQ",  # Stretford Paddock
    "UCDj8BNnhNYtHrH3bGEf5pkg",  # The United Stand
    "UCFqFSBP-vHhIuBbUjB3CUKQ",  # United Peoples TV
    "UCX2kqHDRWWXHqifHFXRolHw",  # Howson Manchester United
    "UCkBdfHFPaRjYDe7T8uyHUkg",  # Premier League (official)
] if GEMINI_AVAILABLE else []

# ── Filters ───────────────────────────────────────────────────────────────────

VI_RE = re.compile(
    r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡ"
    r"ùúụủũưừứựửữỳýỵỷỹđ]", re.I
)

SPAM_RE = re.compile(
    r"^[\s\W\d]*$"
    r"|^[\U0001F300-\U0001FAFF\s]+$"
    r"|follow\s*me|sub4sub"
    r"|t\.me/|bit\.ly/|zalo\.me"
    r"|shopee|lazada|tiki|sendo"
    r"|giảm\s*\d+%|voucher|ưu đãi"
    r"|^.{1,3}$",
    re.I,
)

FOOTBALL_RE = re.compile(
    r"""
    mu\b | man\s*u(nited)? | manchester\s*united | quỷ\s*đỏ | red\s*devil
    | old\s*trafford | theatre\s*of\s*dream | man\s*đần | bệu
    | amorim | carrick | ten\s*hag | mourinho | ferguson | solskjaer | ole
    | garnacho | mainoo | maguire | rashford | hojlund | onana | de\s*gea
    | fernandes | martial | pogba | lukaku | ronaldo | rooney | giggs
    | scholes | ferdinand | van\s*persie | berbatov | vidic | evra
    | premier\s*league | ngoại\s*hạng\s*anh | epl | champions\s*league
    | europa\s*league | fa\s*cup | carabao | super\s*league
    | bóng\s*đá | trận\s*đấu | thi\s*đấu | tỉ\s*số | kết\s*quả | bàn\s*thắng
    | ghi\s*bàn | thủng\s*lưới | penalty | phạt\s*đền | offside | việt\s*vị
    | thủ\s*môn | hậu\s*vệ | tiền\s*vệ | tiền\s*đạo | trung\s*vệ | cánh
    | hlv | huấn\s*luyện\s*viên | chuyển\s*nhượng | ký\s*hợp\s*đồng
    | sa\s*thải | xuống\s*hạng | ra\s*hang | vô\s*địch | cúp | danh\s*hiệu
    | sân\s*vận\s*động | khán\s*giả | cổ\s*động\s*viên | fan | supporter
    | highlight | lineup | đội\s*hình | chiến\s*thuật | pressing | gegenpressing
    | liverpool | man\s*city | chelsea | arsenal | tottenham | newcastle
    | real\s*madrid | barcelona | psg | juventus | inter\s*milan | ac\s*milan
    | bayern | dortmund | ajax | benfica | porto | celtic
    | siuuu | ra\s*hang | bệu | man\s*đần | blv | bình\s*luận\s*viên
    | đá\s*xấu | đá\s*hay | đá\s*đẹp | đá\s*tệ | đội\s*bóng | câu\s*lạc\s*bộ
    | k\+\s*sport | bein\s*sport | trực\s*tiếp\s*bóng\s*đá | xem\s*bóng
    | k\+\b | bein | fpt\s*play | vtv | ssport
    """,
    re.I | re.VERBOSE | re.UNICODE,
)

NOISE_RE = re.compile(
    r"""
    vợ\s*(có\s*bầu|mang\s*thai|sinh\s*con|đang\s*bầu)
    | chúc\s*mừng\s*(sinh\s*nhật|đám\s*cưới|tốt\s*nghiệp|kết\s*hôn)
    | happy\s*birthday
    | chúc\s*(sức\s*khỏe|bình\s*an|an\s*khang|thịnh\s*vượng|vạn\s*sự)
    | công\s*thức\s*(nấu|làm|chế\s*biến)
    | nguyên\s*liệu\s*gồm
    | (lạm\s*phát|gdp|tăng\s*trưởng\s*kinh\s*tế|ngân\s*hàng\s*nhà\s*nước)
    | (cổ\s*phiếu|bitcoin|crypto|đầu\s*tư\s*tài\s*chính|chứng\s*khoán)
    | (liên\s*quân\s*mobile|pubg\s*mobile|genshin\s*impact|free\s*fire\s*pc)
    | (bài\s*tập\s*về\s*nhà|điểm\s*chuẩn\s*đại\s*học|thi\s*thpt)
    | (ca\s*sĩ\s*nổi\s*tiếng|diễn\s*viên\s*phim|kpop\s*idol)
    """,
    re.I | re.VERBOSE | re.UNICODE,
)


def is_vi(text: str) -> bool:
    return text and len(text) >= 4 and len(VI_RE.findall(text)) / len(text) >= 0.04

def is_spam(text: str) -> bool:
    return bool(SPAM_RE.search(text.strip()))

def is_football_related(text: str) -> bool:
    return bool(FOOTBALL_RE.search(text))

def is_noise(text: str) -> bool:
    return bool(NOISE_RE.search(text))

def clean(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"https?://\S+", "", text)).strip()

def fp(text: str) -> str:
    return hashlib.md5(text.lower().encode()).hexdigest()


# ─── Translation helpers ──────────────────────────────────────────────────────



def detect_lang(text: str) -> str:
    """Trả về mã ngôn ngữ ('vi', 'en', ...) hoặc 'unknown'."""
    if not LANGDETECT_AVAILABLE:
        return "unknown"
    try:
        return lang_detect(text)
    except Exception:
        return "unknown"


# ─── Gemini Translation ───────────────────────────────────────────────────────

GEMINI_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    "gemini-2.5-flash-lite:generateContent"
)
_gemini_lock  = Lock()   # rate-limit safety
_gemini_rpm   = 0        # requests this minute (free tier: 15 RPM)
_gemini_min_t = 0.0      # start of current minute window


def translate_batch_gemini(texts: list[str]) -> list[str | None]:
    """
    Dịch một batch comment tiếng Anh sang tiếng Việt bằng Gemini API.
    Trả về list cùng độ dài: mỗi phần tử là bản dịch hoặc None nếu lỗi.
    Gemini free tier: 15 RPM, 1M TPM — batch để tiết kiệm request.
    """
    if not GEMINI_AVAILABLE or not texts:
        return [None] * len(texts)

    global _gemini_rpm, _gemini_min_t

    # Đánh số để map kết quả về đúng vị trí
    numbered = "\n".join(f"[{i+1}] {t}" for i, t in enumerate(texts))
    prompt = (
        "Translate the following numbered English YouTube comments about Manchester United "
        "football to natural Vietnamese. Keep football terms (Premier League, MU, etc.) as-is. "
        "Return ONLY the translations in the same numbered format [1] ... [2] ... "
        "Do not add any explanation.\n\n"
        + numbered
    )

    with _gemini_lock:
        # Rate-limit: tối đa 15 request/phút
        global _gemini_rpm, _gemini_min_t
        now = time.time()
        if now - _gemini_min_t >= 60:
            _gemini_rpm   = 0
            _gemini_min_t = now
        if _gemini_rpm >= 14:   # giữ buffer 1
            wait = 60 - (now - _gemini_min_t) + 1
            log.debug(f"Gemini rate limit — chờ {wait:.1f}s")
            time.sleep(wait)
            _gemini_rpm   = 0
            _gemini_min_t = time.time()

        try:
            r = requests.post(
                GEMINI_URL,
                params={"key": GEMINI_API_KEY},
                json={"contents": [{"parts": [{"text": prompt}]}]},
                timeout=30,
            )
            _gemini_rpm += 1
            if r.status_code != 200:
                log.warning(f"Gemini API {r.status_code}: {r.text[:200]}")
                return [None] * len(texts)
            raw = r.json()["candidates"][0]["content"]["parts"][0]["text"]
        except Exception as e:
            log.warning(f"Gemini translate error: {e}")
            return [None] * len(texts)

    # Parse kết quả: "[1] bản dịch\n[2] bản dịch..."
    result = [None] * len(texts)
    for m in re.finditer(r"\[(\d+)\]\s*(.+?)(?=\[\d+\]|$)", raw, re.S):
        idx  = int(m.group(1)) - 1
        text = m.group(2).strip()
        if 0 <= idx < len(texts) and text:
            result[idx] = text
    return result


# ─── Key Validation ───────────────────────────────────────────────────────────

def validate_keys(keys: list[str]) -> list[str]:
    """
    Validate từng key bằng cách gọi videos.list (1 unit).
    - Key 200 OK         → hợp lệ, còn quota   → dùng được
    - Key 403 quotaExceeded → hợp lệ nhưng HẾT QUOTA hôm nay → LOẠI (không dùng)
    - Key 400 / keyInvalid  → key sai             → LOẠI
    Trả về list key còn quota và sẵn sàng dùng.
    """
    if not keys:
        log.error("❌ Không tìm thấy API key nào trong .env!")
        return []

    log.info(f"{'=' * 55}")
    log.info(f"🔑 Đang validate {len(keys)} API key(s)...")
    valid = []
    sess  = requests.Session()

    for i, key in enumerate(keys, 1):
        masked = key[:8] + "..." + key[-4:]
        try:
            r = sess.get(
                "https://www.googleapis.com/youtube/v3/videos",
                params={"part": "id", "id": "dQw4w9WgXcQ", "key": key},
                timeout=10,
            )
            if r.status_code == 200:
                log.info(f"  ✅ Key {i} ({masked}): OK — còn quota, sẵn sàng dùng")
                valid.append(key)
            elif r.status_code == 403:
                reason = r.json().get("error", {}).get("errors", [{}])[0].get("reason", "")
                if reason == "quotaExceeded":
                    log.warning(f"  ⛔ Key {i} ({masked}): Hết quota hôm nay — loại khỏi pool")
                elif reason == "keyInvalid":
                    log.error(f"  ❌ Key {i} ({masked}): Key không hợp lệ (keyInvalid)")
                else:
                    log.error(f"  ❌ Key {i} ({masked}): 403 — {reason}")
            elif r.status_code == 400:
                log.error(f"  ❌ Key {i} ({masked}): Không hợp lệ (400 Bad Request)")
            else:
                log.warning(f"  ⚠️  Key {i} ({masked}): HTTP {r.status_code} — bỏ qua")
        except Exception as e:
            log.error(f"  ❌ Key {i} ({masked}): Lỗi kết nối — {e}")

    log.info(f"🔑 Validate xong: {len(valid)}/{len(keys)} key còn quota và sử dụng được")
    log.info(f"{'=' * 55}")
    return valid


# ─── Thread-safe Writer ───────────────────────────────────────────────────────

COLS = ["id", "video_id", "video_title", "channel",
        "comment_id", "text",
        "created_at", "crawled_at"]


class Writer:
    """
    Thread-safe CSV writer.
    - Lock bảo vệ self.seen và ghi file → không bao giờ ghi trùng
      dù nhiều thread cùng gọi write() đồng thời.
    """

    def __init__(self, path: Path):
        self.path   = path
        self._lock  = Lock()
        self.seen:  set[str] = set()
        self._total = 0
        path.parent.mkdir(parents=True, exist_ok=True)

        if not path.exists():
            with open(path, "w", newline="", encoding="utf-8-sig") as f:
                csv.DictWriter(f, fieldnames=COLS).writeheader()
        else:
            df = pd.read_csv(path, encoding="utf-8-sig", usecols=["id", "text"],
                             on_bad_lines="skip")
            self.seen   = set(df["id"].dropna().astype(str))
            self._total = len(df)
            log.info(f"Resume: đã có {self._total:,} comments trong output file")

        self._load_existing_dataset()

    def _load_existing_dataset(self):
        """Nạp MD5 fingerprint của existing dataset để tránh crawl lại text cũ."""
        if not EXISTING_DATASET.exists():
            log.warning(f"⚠️  Không tìm thấy {EXISTING_DATASET} — bỏ qua lọc dataset cũ")
            return
        try:
            df_ex  = pd.read_csv(EXISTING_DATASET, usecols=["text"], on_bad_lines="skip")
            before = len(self.seen)
            for text in df_ex["text"].dropna():
                self.seen.add(fp(str(text)))
            log.info(f"📂 Existing dataset: {len(df_ex):,} rows → "
                     f"+{len(self.seen)-before:,} fingerprints nạp vào bộ lọc")
        except Exception as e:
            log.warning(f"⚠️  Không thể load existing dataset: {e}")

    def write(self, rows: list) -> int:
        """Ghi rows mới. Thread-safe — lock bao trùm cả check seen và ghi file."""
        if not rows:
            return 0
        with self._lock:
            new = []
            for r in rows:
                k = fp(r["text"])
                if k in self.seen:
                    continue
                self.seen.add(k)
                r["id"] = k
                new.append(r)
            if not new:
                return 0
            with open(self.path, "a", newline="", encoding="utf-8-sig") as f:
                csv.DictWriter(f, fieldnames=COLS).writerows(new)
            self._total += len(new)
            return len(new)

    @property
    def count(self) -> int:
        with self._lock:
            return self._total


# ─── State ────────────────────────────────────────────────────────────────────

_state_lock = Lock()

def load_state() -> dict:
    if STATE_FILE.exists():
        return json.loads(STATE_FILE.read_text())
    return {"crawled_video_ids": [], "pending_video_ids": [], "days_run": [], "total_comments": 0}

def save_state(state: dict):
    with _state_lock:
        STATE_FILE.write_text(json.dumps(state, ensure_ascii=False, indent=2))


# ─── YouTube API Client (1 instance per thread/key) ───────────────────────────

class YT:
    BASE = "https://www.googleapis.com/youtube/v3"

    def __init__(self, key: str, label: str = ""):
        self.key        = key
        self.label      = label or (key[:8] + "..." + key[-4:])
        self.units_used = 0
        self.exhausted  = False
        self.sess       = requests.Session()

    def _get(self, ep: str, params: dict) -> dict | None:
        if self.exhausted:
            return None
        params["key"] = self.key
        try:
            r = self.sess.get(f"{self.BASE}/{ep}", params=params, timeout=20)
            if r.status_code == 403:
                data   = r.json()
                reason = data.get("error", {}).get("errors", [{}])[0].get("reason", "")
                if reason == "quotaExceeded":
                    log.warning(f"🚫 [{self.label}] Hết quota — thread này dừng.")
                    self.exhausted = True
                    return None
                log.warning(f"[{self.label}] 403: {data}")
                return None
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r.json()
        except Exception as e:
            log.warning(f"[{self.label}] API error [{ep}]: {e}")
            return None

    def search_video_ids(self, query: str, max_results: int = 50) -> list:
        videos, tok = [], None
        while len(videos) < max_results and not self.exhausted:
            params = {
                "part": "id,snippet", "q": query, "type": "video",
                "relevanceLanguage": "vi", "regionCode": "VN",
                "maxResults": min(50, max_results), "order": "relevance",
            }
            if tok:
                params["pageToken"] = tok
            data = self._get("search", params)
            self.units_used += 100
            if not data:
                break
            for item in data.get("items", []):
                if "videoId" in item.get("id", {}):
                    videos.append({"id": item["id"]["videoId"],
                                   "title": item["snippet"]["title"]})
            tok = data.get("nextPageToken")
            if not tok or len(videos) >= max_results:
                break
            time.sleep(SLEEP)
        return videos[:max_results]

    def channel_video_ids(self, channel_id: str, max_results: int = 200) -> list:
        data = self._get("channels", {"part": "contentDetails", "id": channel_id})
        self.units_used += 1
        if not data or not data.get("items"):
            return []
        pl     = data["items"][0]["contentDetails"]["relatedPlaylists"]["uploads"]
        videos = []
        tok    = None
        while len(videos) < max_results and not self.exhausted:
            p = {"part": "snippet", "playlistId": pl, "maxResults": 50}
            if tok:
                p["pageToken"] = tok
            data = self._get("playlistItems", p)
            self.units_used += 1
            if not data:
                break
            for item in data.get("items", []):
                s = item["snippet"]
                videos.append({"id": s["resourceId"]["videoId"], "title": s["title"]})
            tok = data.get("nextPageToken")
            if not tok or len(videos) >= max_results:
                break
            time.sleep(SLEEP)
        return videos

    def crawl_comments(self, video: dict, writer: Writer) -> tuple[int, int]:
        """Crawl toàn bộ comments của 1 video. Trả về (added, filtered)."""
        video_id  = video["id"]
        title     = video.get("title", "")
        channel   = video.get("channel", "youtube")
        is_en_ch  = video.get("is_en_channel", False)
        added = filtered = 0
        tok   = None

        params = {
            "part": "snippet", "videoId": video_id,
            "maxResults": 100, "textFormat": "plainText",
            "order": "relevance",
        }

        while not self.exhausted:
            if tok:
                params["pageToken"] = tok
            data = self._get("commentThreads", params)
            self.units_used += 1
            if not data:
                break

            raw_items = []
            for item in data.get("items", []):
                snip = item["snippet"]["topLevelComment"]["snippet"]
                text = clean(snip.get("textDisplay", ""))
                if not text:
                    continue
                raw_items.append((item, snip, text))

            if is_en_ch:
                # ── Kênh EN: filter EN → batch dịch → filter bóng đá ─────────
                en_items = []
                for item, snip, text in raw_items:
                    if detect_lang(text) not in ("en", "unknown"):
                        filtered += 1; continue
                    if is_spam(text):
                        filtered += 1; continue
                    en_items.append((item, snip, text))

                # Batch dịch (1 Gemini request / page)
                translations = translate_batch_gemini([t for _, _, t in en_items])

                rows = []
                for (item, snip, orig), translated in zip(en_items, translations):
                    if not translated:
                        filtered += 1; continue
                    # Filter bóng đá / MU sau khi dịch
                    if is_spam(translated) or is_noise(translated):
                        filtered += 1; continue
                    if not is_football_related(translated):
                        filtered += 1; continue
                    rows.append({
                        "video_id":    video_id,
                        "video_title": title[:100],
                        "channel":     channel,
                        "comment_id":  item["id"],
                        "text":        translated,
                        "created_at":  snip.get("publishedAt", ""),
                        "crawled_at":  datetime.utcnow().isoformat(),
                    })
            else:
                # ── Kênh VN: filter bình thường ──────────────────────────────
                rows = []
                for item, snip, text in raw_items:
                    if not is_vi(text):               filtered += 1; continue
                    if is_spam(text):                  filtered += 1; continue
                    if is_noise(text):                 filtered += 1; continue
                    if not is_football_related(text):  filtered += 1; continue
                    rows.append({
                        "video_id":    video_id,
                        "video_title": title[:100],
                        "channel":     channel,
                        "comment_id":  item["id"],
                        "text":        text,
                        "created_at":  snip.get("publishedAt", ""),
                        "crawled_at":  datetime.utcnow().isoformat(),
                    })

            n        = writer.write(rows)
            added   += n
            filtered += len(rows) - n

            tok = data.get("nextPageToken")
            if not tok:
                break
            time.sleep(SLEEP)

        return added, filtered


# ─── Video Discovery (rotate key khi hết quota) ──────────────────────────────

def discover_videos(valid_keys: list[str], state: dict) -> list:
    """
    Tìm video mới từ search queries + channels.
    Tự động chuyển sang key tiếp theo nếu key hiện tại hết quota trong lúc discovery.
    """
    crawled_set = set(state["crawled_video_ids"])
    pending     = list(state["pending_video_ids"])

    # Pool key cho discovery — dùng lần lượt khi exhausted
    key_pool = [YT(k, f"K{i+1}-disc") for i, k in enumerate(valid_keys)]
    key_idx  = 0

    def current_yt() -> YT | None:
        """Trả về YT instance còn quota, tự rotate nếu cần."""
        nonlocal key_idx
        while key_idx < len(key_pool):
            yt = key_pool[key_idx]
            if not yt.exhausted:
                return yt
            key_idx += 1
            if key_idx < len(key_pool):
                log.warning(f"🔄 Discovery chuyển sang {key_pool[key_idx].label}")
        return None   # tất cả đã hết quota

    # 1. Search queries
    log.info("🔍 Discovery: search queries...")
    search_units = 0
    for q in SEARCH_QUERIES:
        yt = current_yt()
        if yt is None or search_units >= DAILY_SEARCH_BUDGET:
            if yt is None:
                log.warning("⚠️  Tất cả key hết quota trong lúc search — bỏ qua phần còn lại")
            break
        videos = yt.search_video_ids(q, max_results=200)
        new_v  = [v for v in videos if v["id"] not in crawled_set]
        for v in new_v:
            v["channel"] = "search"
            pending.append(v)
        pages = max(1, (len(videos) + 49) // 50)   # mỗi page 50 results = 100 units
        search_units += pages * 100
        log.info(f"  🔎 '{q[:40]}': {len(videos)} total, +{len(new_v)} mới [{yt.label}] ({pages} pages)")
        time.sleep(SLEEP)

    # 2. Channels VN
    log.info("🔍 Discovery: channels VN...")
    ch_units = 0
    for ch_id in YT_CHANNELS:
        yt = current_yt()
        if yt is None or ch_units >= DAILY_CHANNEL_BUDGET:
            if yt is None:
                log.warning("⚠️  Tất cả key hết quota trong lúc channel discovery")
            break
        before   = yt.units_used
        videos   = yt.channel_video_ids(ch_id, max_results=200)
        ch_units += (yt.units_used - before)
        new_v    = [v for v in videos if v["id"] not in crawled_set]
        for v in new_v:
            v["channel"]       = ch_id
            v["is_en_channel"] = False
            pending.append(v)
        log.info(f"  📺 VN {ch_id[:24]}: {len(videos)} total, +{len(new_v)} mới [{yt.label}]")
        time.sleep(SLEEP)

    # 3. Channels EN (dịch comment)
    if YT_CHANNELS_EN:
        log.info("🔍 Discovery: channels EN (Gemini dịch comment)...")
        for ch_id in YT_CHANNELS_EN:
            yt = current_yt()
            if yt is None or ch_units >= DAILY_CHANNEL_BUDGET * 2:
                break
            before   = yt.units_used
            videos   = yt.channel_video_ids(ch_id, max_results=200)
            ch_units += (yt.units_used - before)
            new_v    = [v for v in videos if v["id"] not in crawled_set]
            for v in new_v:
                v["channel"]       = ch_id
                v["is_en_channel"] = True
                pending.append(v)
            log.info(f"  📺 EN {ch_id[:24]}: {len(videos)} total, +{len(new_v)} mới [{yt.label}]")
            time.sleep(SLEEP)
    else:
        log.info("⏭️  Bỏ qua kênh EN (GEMINI_API_KEY chưa set hoặc langdetect chưa cài)")

    # Dedup
    seen_p, deduped = set(), []
    for v in pending:
        if v["id"] not in seen_p:
            seen_p.add(v["id"])
            deduped.append(v)

    total_units = sum(yt.units_used for yt in key_pool)
    log.info(f"📋 Queue: {len(deduped)} videos (discovery dùng {total_units} units tổng cộng)")
    return deduped


# ─── Worker (1 thread / key) ──────────────────────────────────────────────────

def worker(key: str, key_idx: int,
           video_queue: Queue, writer: Writer,
           done_event: Event,
           crawled_ids: list, crawled_lock: Lock,
           pbar: tqdm) -> dict:
    """
    Thread worker: liên tục lấy video từ queue và crawl.
    Dừng khi: queue rỗng | key hết quota | done_event set (đủ TARGET).
    """
    label = f"K{key_idx+1}({key[:8]}...{key[-4:]})"
    yt    = YT(key, label)
    stats = {"added": 0, "filtered": 0, "videos": 0}

    log.info(f"🟢 [{label}] Thread khởi động")

    while not done_event.is_set() and not yt.exhausted:
        try:
            video = video_queue.get(timeout=5)
        except Empty:
            break

        if writer.count >= TARGET:
            done_event.set()
            video_queue.task_done()
            break

        n_added, n_filtered = yt.crawl_comments(video, writer)
        stats["added"]    += n_added
        stats["filtered"] += n_filtered
        stats["videos"]   += 1

        with crawled_lock:
            crawled_ids.append(video["id"])

        pbar.update(1)
        pbar.set_postfix({
            "total":       f"{writer.count:,}",
            f"u{key_idx+1}": yt.units_used,
            "+keep":       n_added,
            "ok":          "✅" if not yt.exhausted else "❌",
        })

        video_queue.task_done()
        time.sleep(SLEEP)

    status = "quota exhausted" if yt.exhausted else "queue empty / target reached"
    log.info(f"🔵 [{label}] Dừng ({status}) — "
             f"videos={stats['videos']}, added={stats['added']}, units={yt.units_used}")
    return stats


# ─── Main ─────────────────────────────────────────────────────────────────────

def run_daily(force: bool = False):
    # 1. Validate
    valid_keys = validate_keys(API_KEYS)
    if not valid_keys:
        log.error("❌ Không có key hợp lệ, dừng.")
        return

    num_threads = len(valid_keys)
    log.info(f"⚡ {num_threads} thread(s) song song — mỗi thread dùng 1 key riêng biệt")

    # 2. Init
    OUTPUT_DIR.mkdir(exist_ok=True)
    writer = Writer(OUTPUT_FILE)
    state  = load_state()
    today  = str(date.today())

    if today in state["days_run"] and not force:
        log.warning(f"Hôm nay ({today}) đã chạy. Dùng --force để chạy lại.")
        return

    log.info(f"{'=' * 55}")
    log.info(f"Ngày {today} | Hiện có: {writer.count:,} / {TARGET:,}")
    log.info(f"{'=' * 55}")

    if writer.count >= TARGET:
        log.info("✅ Đã đủ target!")
        return

    # 3. Discovery video (single-thread, dùng Key1)
    pending = state["pending_video_ids"]
    if len(pending) < 50:
        pending = discover_videos(valid_keys, state)

    # 4. Đổ video vào queue
    video_queue = Queue()
    for v in pending:
        video_queue.put(v)
    log.info(f"💬 Bắt đầu crawl {video_queue.qsize()} videos với {num_threads} thread(s)...")

    # 5. Multi-thread crawl
    done_event   = Event()
    crawled_ids  = list(state["crawled_video_ids"])
    crawled_lock = Lock()
    total_stats  = {"added": 0, "filtered": 0, "videos": 0}

    pbar = tqdm(total=len(pending), desc="Videos", unit="video")

    with ThreadPoolExecutor(max_workers=num_threads) as executor:
        futures = {
            executor.submit(
                worker, key, idx,
                video_queue, writer,
                done_event, crawled_ids, crawled_lock, pbar
            ): idx
            for idx, key in enumerate(valid_keys)
        }
        for f in as_completed(futures):
            try:
                s = f.result()
                total_stats["added"]    += s["added"]
                total_stats["filtered"] += s["filtered"]
                total_stats["videos"]   += s["videos"]
            except Exception as e:
                log.error(f"Thread {futures[f]+1} lỗi: {e}")

    pbar.close()

    # 6. Lấy lại video chưa crawl trong queue
    remaining = []
    while not video_queue.empty():
        try:
            remaining.append(video_queue.get_nowait())
        except Empty:
            break

    # 7. Lưu state
    state["pending_video_ids"] = remaining
    state["crawled_video_ids"] = crawled_ids[-1000:]
    state["days_run"].append(today)
    state["total_comments"]    = writer.count
    save_state(state)

    total = total_stats["added"] + total_stats["filtered"]
    rate  = total_stats["added"] / total * 100 if total else 0

    log.info(f"{'=' * 55}")
    log.info(f"📊 KẾT QUẢ ({today})")
    log.info(f"  Threads        : {num_threads}")
    log.info(f"  Videos crawled : {total_stats['videos']:,}")
    log.info(f"  Comment GIỮ    : {writer.count:,} / {TARGET:,}")
    log.info(f"  Comment BỎ     : {total_stats['filtered']:,}")
    log.info(f"  Tỉ lệ giữ lại  : {rate:.1f}%")
    log.info(f"  Video còn lại  : {len(remaining):,} (sẽ tiếp tục ngày mai)")
    log.info(f"{'=' * 55}")


def show_stats():
    if not OUTPUT_FILE.exists():
        print("Chưa có data.")
        return
    df    = pd.read_csv(OUTPUT_FILE, encoding="utf-8-sig")
    state = load_state()
    print(f"\n{'=' * 50}")
    print(f"  THỐNG KÊ MU YOUTUBE CRAWLER")
    print(f"{'=' * 50}")
    print(f"  Tổng comments : {len(df):,}")
    print(f"  Ngày đã chạy  : {len(state['days_run'])}")
    print(f"  Tiến độ       : {len(df) / TARGET * 100:.1f}% ({len(df):,}/{TARGET:,})")
    print(f"  Video pending  : {len(state['pending_video_ids']):,}")
    print(f"\nTop 5 video:")
    print(df.groupby("video_title")["text"].count()
          .sort_values(ascending=False).head(5).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="YouTube MU Crawler")
    parser.add_argument("--stats", action="store_true", help="Xem thống kê")
    parser.add_argument("--force", action="store_true", help="Chạy lại dù đã chạy hôm nay")
    args = parser.parse_args()

    if args.stats:
        show_stats()
    else:
        run_daily(force=args.force)