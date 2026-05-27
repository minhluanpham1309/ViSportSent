"""
filter_football.py
───────────────────
Lọc comment không liên quan bóng đá / thể thao khỏi combined_dataset.csv.

Chiến lược 2 bước (tiết kiệm chi phí LLM):
  Bước 1 – Keyword filter (nhanh, miễn phí):
      • Có từ khoá bóng đá rõ ràng  → GIỮ ngay (is_football = 1)
      • Có từ khoá phi thể thao rõ ràng → BỎ ngay  (is_football = 0)
      • Không chắc → chuyển sang Bước 2

  Bước 2 – Gemini LLM song song nhiều luồng (chỉ row không chắc):
      Dùng Gemini để phân loại 0/1, batch 20 row/lần.

Output:
  combined_dataset_filtered_new.csv   (chỉ giữ row is_football = 1)
  combined_dataset_labeled.csv    (toàn bộ + cột is_football + source)

Cài đặt:  pip install google-generativeai pandas tqdm python-dotenv
.env:     GEMINI_API_KEY=AIza...
"""

import os, re, time, threading
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
from concurrent.futures import ThreadPoolExecutor, as_completed

load_dotenv()

# ─── Config ───────────────────────────────────────────────────────────────────
INPUT_FILE    = "mu_comments/mu_youtube_comments_new.csv"
OUTPUT_FULL   = "mu_comments/combined_dataset_labeled_v1.csv"
OUTPUT_CLEAN  = "mu_comments/combined_dataset_filtered_new_v1.csv"
GEMINI_MODEL  = "gemini-2.5-flash-lite"
MAX_WORKERS   = 5     # số luồng song song (tăng nếu dùng API trả phí)
CHECKPOINT_EVERY = 200  # lưu file sau mỗi N row hoàn thành
SLEEP         = 0.0    # không cần sleep khi dùng multi-thread
MAX_RETRIES   = 3

# ─── Keyword lists ────────────────────────────────────────────────────────────
# Nếu text khớp BẤT KỲ regex nào → giữ luôn (is_football = 1)
FOOTBALL_PATTERNS = [
    # Câu lạc bộ & giải đấu
    r"\bmu\b", r"man(chester)?\s*(united|u(nite)?d?)", r"\bman\s+u\b",
    r"premier\s*league", r"champions\s*league", r"\bpl\b", r"\bucl\b",
    r"europa\s*league", r"\bfa\s*cup\b", r"carabao", r"efl",
    r"arsenal", r"chelsea", r"liverpool", r"city\b", r"tottenham", r"\bspurs\b",
    r"newcastle", r"villa", r"everton", r"westham", r"brighton", r"fulham",
    r"bournemouth", r"wolves", r"leicester", r"ipswich", r"southampton",
    r"real\s*madrid", r"barcelona", r"juventus", r"psg", r"bayern",
    r"inter\b", r"milan\b", r"atletico", r"dortmund", r"napoli",

    # Vị trí & thuật ngữ bóng đá
    r"bóng\s*đá", r"cầu\s*thủ", r"thủ\s*môn", r"tiền\s*đạo", r"tiền\s*vệ",
    r"hậu\s*vệ", r"trận\s*đấu", r"thi\s*đấu", r"thi\s*trận",
    r"huấn\s*luyện\s*viên", r"\bhlv\b", r"bàn\s*thắng", r"bàn\s*thua",
    r"penalty", r"free\s*kick", r"corner", r"offside", r"vàrcard",
    r"thẻ\s*(vàng|đỏ)", r"sân\s*cỏ", r"sân\s*vận\s*động", r"old\s*trafford",
    r"wembley", r"anfield", r"emirate", r"etihad", r"stamford",
    r"đội\s*bóng", r"đội\s*hình", r"đội\s*tuyển",
    r"liga", r"serie\s*a", r"bundesliga", r"ligue\s*1",
    r"transfer", r"chuyển\s*nhượng", r"gia\s*hạn", r"mượn",

    # Cầu thủ / HLV MU (và các đội lớn)
    r"amorim", r"maguire", r"rashford", r"fernandes", r"dalot", r"de\s*gea",
    r"onana", r"antony", r"sancho", r"garnacho", r"mount", r"eriksen",
    r"varane", r"lindelof", r"shaw", r"malacia", r"mainoo", r"ugarte",
    r"zirkzee", r"mazraoui", r"dorgu", r"sesko", r"mbappé", r"haaland",
    r"salah", r"van\s*dijk", r"saka", r"gabriel", r"odegaard",

    # Slang bóng đá
    r"vào\s*hang", r"chui\s*hang", r"ra\s*hang", r"mờ\s*ngu", r"man\s*đần",
    r"bệu", r"gánh\s*xiếc", r"tấu\s*hài", r"glory", r"nhuộm\s*đỏ",
]

# Nếu text khớp BẤT KỲ regex nào (VÀ không khớp football) → bỏ (is_football = 0)
NON_FOOTBALL_PATTERNS = [
    r"\bphim\b", r"điện\s*ảnh", r"diễn\s*viên", r"đạo\s*diễn", r"nhân\s*vật",
    r"tập\s*\d+", r"bộ\s*phim", r"series\b", r"anime", r"manga",
    r"ca\s*sĩ", r"âm\s*nhạc", r"bài\s*hát", r"album", r"concert",
    r"nấu\s*ăn", r"món\s*ăn", r"công\s*thức", r"nguyên\s*liệu",
    r"thời\s*trang", r"quần\s*áo", r"make\s*up",
    r"điện\s*thoại", r"laptop", r"máy\s*tính", r"công\s*nghệ",
    r"chứng\s*khoán", r"cổ\s*phiếu", r"bitcoin", r"crypto",
    r"chính\s*trị", r"bầu\s*cử", r"chính\s*phủ",
    r"du\s*lịch", r"khách\s*sạn", r"nhà\s*hàng",
    r"game\b(?!.*bóng)", r"esport", r"liên\s*quân", r"lmht", r"lol\b",
]

def _compile(patterns: list[str]):
    return re.compile("|".join(patterns), re.IGNORECASE | re.UNICODE)

RE_FOOTBALL     = _compile(FOOTBALL_PATTERNS)
RE_NON_FOOTBALL = _compile(NON_FOOTBALL_PATTERNS)

def keyword_filter(text: str) -> int | None:
    """
    Trả về:
      1   → chắc chắn bóng đá
      0   → chắc chắn không phải bóng đá
      None→ không chắc, cần LLM
    """
    t = str(text)
    if RE_FOOTBALL.search(t):
        return 1
    if RE_NON_FOOTBALL.search(t):
        return 0
    return None   # uncertain

# ─── Gemini LLM ───────────────────────────────────────────────────────────────
SYSTEM_PROMPT_FILTER = """Bạn là bộ lọc nội dung cho dataset comment bóng đá Manchester United.
Trả lời 1 nếu comment liên quan đến bóng đá / thể thao, 0 nếu không liên quan.
Chỉ trả về đúng 1 ký tự: 0 hoặc 1."""

def build_filter_prompt(comments: list[str]) -> str:
    text = str(comments[0]).replace("\n", " ").strip()
    return f'Comment: "{text}"\nOutput (0 hoặc 1):'

# Safety settings: tắt block để xử lý được comment chứa slang / chửi thề
GEMINI_SAFETY = [
    {"category": "HARM_CATEGORY_HATE_SPEECH",        "threshold": "BLOCK_NONE"},
    {"category": "HARM_CATEGORY_DANGEROUS_CONTENT",  "threshold": "BLOCK_NONE"},
    {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT",  "threshold": "BLOCK_NONE"},
    {"category": "HARM_CATEGORY_HARASSMENT",         "threshold": "BLOCK_NONE"},
]

_DEBUG_COUNT = [3]
_DEBUG_LOCK  = threading.Lock()
_PRINT_LOCK  = threading.Lock()

def llm_classify_one(comment: str) -> int:
    """Classify 1 comment, thread-safe."""
    import google.generativeai as genai
    genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
    model = genai.GenerativeModel(
        model_name=GEMINI_MODEL,
        system_instruction=SYSTEM_PROMPT_FILTER,
        generation_config={"temperature": 0, "max_output_tokens": 8},
    )

    raw = ""
    for attempt in range(MAX_RETRIES):
        try:
            response = model.generate_content(
                build_filter_prompt([comment]),
                safety_settings=GEMINI_SAFETY,
            )
            raw = response.text.strip()

            with _DEBUG_LOCK:
                if _DEBUG_COUNT[0] > 0:
                    print(f"\n🔎 DEBUG: {raw!r} ← {str(comment)[:60]!r}")
                    _DEBUG_COUNT[0] -= 1

            found = re.findall(r'(?<!\d)[01](?!\d)', raw)
            if found:
                return int(found[0])
            raise ValueError(f"Không tìm thấy 0/1. Raw: {raw!r}")

        except Exception as e:
            if attempt < MAX_RETRIES - 1:
                time.sleep(2 ** attempt)
            else:
                with _PRINT_LOCK:
                    print(f"\n⚠️  LLM lỗi: {e} | raw: {raw!r}")
                return 1  # fallback: giữ lại

def llm_filter_batch(comments: list[str]) -> list[int]:
    return [llm_classify_one(c) for c in comments]

# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    if not os.getenv("GEMINI_API_KEY"):
        print("❌ Thiếu GEMINI_API_KEY trong .env")
        return

    # ── Load: ưu tiên checkpoint nếu đã có ───────────────────────────────────
    if os.path.exists(OUTPUT_FULL):
        df = pd.read_csv(OUTPUT_FULL, encoding="utf-8-sig")
        print(f"🔄 Resume từ checkpoint: {OUTPUT_FULL}")
    else:
        df = pd.read_csv(INPUT_FILE, encoding="utf-8-sig")
        print(f"📂 Đọc mới từ: {INPUT_FILE}")

    if "is_football" not in df.columns:
        df["is_football"] = None
    if "filter_source" not in df.columns:
        df["filter_source"] = None

    total       = len(df)
    already     = df["is_football"].notna().sum()
    remaining   = total - already
    pct_done    = already / total * 100 if total else 0

    print(f"   Tổng rows      : {total:,}")
    print(f"   Đã xử lý      : {already:,} ({pct_done:.1f}%)")
    print(f"   Còn lại        : {remaining:,} ({100-pct_done:.1f}%)")

    if remaining == 0:
        print("\n✅ Đã xử lý hết rồi! Xuất file clean...")
        _export_and_stats(df)
        return

    texts       = df["text"].fillna("").tolist()
    is_football = df["is_football"].tolist()
    sources     = df["filter_source"].tolist()

    # ── Bước 1: Keyword filter (chỉ row chưa có nhãn) ─────────────────────────
    uncertain_idx = []
    keyword_kept = keyword_removed = 0

    print("\n🔍 Bước 1: Keyword filter (rows chưa xử lý)...")
    for i, text in enumerate(texts):
        if pd.notna(is_football[i]):   # đã có nhãn → bỏ qua
            continue
        result = keyword_filter(text)
        if result is not None:
            is_football[i] = result
            sources[i]     = "keyword"
            if result == 1: keyword_kept += 1
            else:           keyword_removed += 1
        else:
            uncertain_idx.append(i)

    print(f"   ✅ Giữ  (keyword): {keyword_kept:,}")
    print(f"   ❌ Bỏ   (keyword): {keyword_removed:,}")
    print(f"   ❓ Uncertain      : {len(uncertain_idx):,} → LLM")

    # ── Bước 2: LLM song song (chỉ row uncertain chưa có nhãn) ──────────────
    pending = [i for i in uncertain_idx if pd.isna(is_football[i])]

    if pending:
        done_so_far  = sum(1 for v in is_football if pd.notna(v))
        print(f"\n🤖 Bước 2: LLM song song {MAX_WORKERS} luồng")
        print(f"   Cần xử lý : {len(pending):,} rows")
        print(f"   Tiến độ   : {done_so_far:,}/{total:,} ({done_so_far/total*100:.1f}%)")

        lock       = threading.Lock()
        done_count = [0]

        def save_checkpoint():
            df["is_football"]   = is_football
            df["filter_source"] = sources
            df.to_csv(OUTPUT_FULL, index=False, encoding="utf-8-sig")
            _done = sum(1 for v in is_football if pd.notna(v))
            tqdm.write(f"💾 Checkpoint: {_done:,}/{total:,} ({_done/total*100:.1f}%) đã xử lý")

        pbar = tqdm(
            total=len(pending),
            desc="LLM filter",
            unit="row",
            bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]"
        )

        def process_one(global_i: int):
            label = llm_classify_one(texts[global_i])
            with lock:
                is_football[global_i] = label
                sources[global_i]     = "llm"
                done_count[0] += 1
                pbar.update(1)
                if done_count[0] % CHECKPOINT_EVERY == 0:
                    save_checkpoint()
            return global_i, label

        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = {executor.submit(process_one, i): i for i in pending}
            for future in as_completed(futures):
                try:
                    future.result()
                except Exception as e:
                    with _PRINT_LOCK:
                        print(f"\n⚠️  Thread lỗi: {e}")

        pbar.close()
        save_checkpoint()
    else:
        print("✅ Không còn row nào cần LLM")

    _export_and_stats(df, is_football, sources)


def _export_and_stats(df: pd.DataFrame, is_football=None, sources=None):
    if is_football is not None:
        df["is_football"]   = is_football
        df["filter_source"] = sources

    # Tổng kết % xử lý
    total     = len(df)
    processed = df["is_football"].notna().sum()
    unprocessed = total - processed

    df.to_csv(OUTPUT_FULL, index=False, encoding="utf-8-sig")

    df_clean = df[df["is_football"] == 1].drop(columns=["is_football", "filter_source"])
    df_clean.to_csv(OUTPUT_CLEAN, index=False, encoding="utf-8-sig")

    kept      = (df["is_football"] == 1).sum()
    removed   = (df["is_football"] == 0).sum()
    kw_kept   = ((df["is_football"] == 1) & (df["filter_source"] == "keyword")).sum()
    kw_rm     = ((df["is_football"] == 0) & (df["filter_source"] == "keyword")).sum()
    llm_kept  = ((df["is_football"] == 1) & (df["filter_source"] == "llm")).sum()
    llm_rm    = ((df["is_football"] == 0) & (df["filter_source"] == "llm")).sum()

    print(f"\n{'='*55}")
    print(f"✅ XONG!")
    print(f"\n📊 Tiến độ xử lý:")
    print(f"   Đã xử lý        : {processed:>7,} / {total:,} ({processed/total*100:.1f}%)")
    if unprocessed:
        print(f"   ⚠️  Chưa xử lý   : {unprocessed:>7,} rows (chạy lại để tiếp tục)")
    print(f"\n📊 Kết quả (trong {processed:,} rows đã xử lý):")
    print(f"   ✅ Giữ lại (is_football=1) : {kept:>7,} ({kept/processed*100:.1f}%)")
    print(f"   ❌ Loại bỏ (is_football=0) : {removed:>7,} ({removed/processed*100:.1f}%)")
    print(f"\n📊 Theo phương pháp:")
    print(f"   Keyword → giữ  : {kw_kept:>7,}")
    print(f"   Keyword → bỏ   : {kw_rm:>7,}")
    print(f"   LLM     → giữ  : {llm_kept:>7,}")
    print(f"   LLM     → bỏ   : {llm_rm:>7,}")
    print(f"\n💾 Full checkpoint : {OUTPUT_FULL}")
    print(f"💾 Clean (bóng đá) : {OUTPUT_CLEAN} ({len(df_clean):,} rows)")

if __name__ == "__main__":
    main()
