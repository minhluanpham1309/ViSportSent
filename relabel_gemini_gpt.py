"""
relabel_gemini_gpt.py
──────────────────────
Dùng Gemini + GPT để re-label sentiment, so sánh với nhãn cũ (Claude).
Cột `agreement` : 1 = cả 3 mô hình đồng thuận, 0 = không đồng thuận.
Cột `sentiment` : nhãn tổng hợp bằng majority voting (Claude + Gemini + GPT).

Sau khi re-label xong, script tự động:
  - Tạo cột `sentiment` bằng majority voting.
  - Tìm các row không đồng thuận (agreement=0) nhưng có đúng 2/3 model
    cùng nhãn (partial consensus).
  - Lấy 70% ngẫu nhiên trong nhóm đó và lưu ra file riêng để review.

Cài đặt:
    pip install openai google-generativeai pandas tqdm python-dotenv

Cấu hình .env:
    OPENAI_API_KEY=sk-...
    GEMINI_API_KEY=AIza...

Chạy toàn bộ (re-label + sampling):
    python relabel_gemini_gpt.py

Chỉ filter & lấy 70% sample từ file đã re-label (không gọi API):
    python relabel_gemini_gpt.py --sample-only
    python relabel_gemini_gpt.py --sample-only --input mu_comments/my_file.csv
"""

import os
import json
import re
import time
import threading
import argparse
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
from concurrent.futures import ThreadPoolExecutor, as_completed

load_dotenv()

# ─── Config ───────────────────────────────────────────────────────────────────
INPUT_FILE   = "mu_comments/mu_youtube_comments_new_v2_label_cleaned_normalized.csv"   # file đã có nhãn Claude
OUTPUT_FILE  = "mu_comments/mu_youtube_comments_new_v2_label_cleaned_relabeled.csv"
SAMPLE_FILE  = "mu_comments/two_model_agree_70pct_sample_v1.csv"  # 70% rows không đồng thuận nhưng 2/3 model giống nhau
BATCH_SIZE   = 10    # số comment mỗi batch gửi lên model
SLEEP        = 0.2   # sleep giữa các batch (giảm vì đã song song)
MAX_RETRIES  = 3
MAX_WORKERS  = 4     # số batch xử lý đồng thời (tăng nếu quota API cho phép)

OPENAI_MODEL = "gpt-4o-mini"           # rẻ + nhanh
GEMINI_MODEL = "gemini-2.5-flash-lite" # rẻ nhất, nhanh nhất

VALID_LABELS = {"positive", "negative", "neutral"}

# Lock bảo vệ việc ghi CSV checkpoint từ nhiều thread
_save_lock = threading.Lock()

# ─── Prompt ───────────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """Bạn là chuyên gia phân tích cảm xúc (sentiment analysis) cho comment bóng đá tiếng Việt về Manchester United.

Nhiệm vụ: Gán nhãn sentiment cho mỗi comment theo 3 nhãn:
- positive: cổ vũ, khen ngợi, vui mừng, hy vọng, tự hào về MU hoặc cầu thủ
- negative: chỉ trích, thất vọng, buồn, tức giận, chê bai MU hoặc cầu thủ  
- neutral: thông tin trung lập, hỏi đáp, không rõ cảm xúc

TỪ ĐIỂN TIẾNG LÓNG (SLANG DICTIONARY) BẮT BUỘC ÁP DỤNG:
- Nhóm Tiêu cực (Negative - Thất bại, châm biếm): "vào hang", "chui hang", "mờ ngu", "man đần", "bệu", "gánh xiếc", "tấu hài", "cook" (bị sa thải/thua), "no hope", "trọc ngu", "đần", "phế", "mù mắt", "ăn hên", "rùa", "phá hoại", "nhục".
- Nhóm Tích cực (Positive - Chiến thắng, tự hào): "ra hang", "ra khỏi hang" (MU thắng nên fan được ra ngoài), "nhuộm đỏ", "glory", "mãi đỉnh", "cứu thầy", "siêu phẩm", "tôn trọng", "respect".

Quy tắc:
1. Chỉ trả về JSON, không giải thích thêm.
2. Xét toàn bộ ngữ cảnh và BẮT BUỘC đối chiếu với TỪ ĐIỂN TIẾNG LÓNG ở trên. 
3. Chú ý châm biếm (sarcasm): Nếu câu chứa từ khen ngợi nhưng đi kèm với từ lóng tiêu cực (ví dụ: "đẳng cấp man đần", "đỉnh cao gánh xiếc"), hãy đánh nhãn negative.
4. Format: {"labels": ["positive", "negative", "neutral", ...]} theo đúng thứ tự input."""

def build_user_prompt(comments: list[str]) -> str:
    # Sanitize: xóa newline bên trong comment để model không đếm nhầm
    cleaned = [c.replace("\n", " ").replace("\r", " ").strip() for c in comments]
    lines = "\n".join(f"[{i+1}] {c}" for i, c in enumerate(cleaned))
    return (
        f"Dưới đây là ĐÚNG {len(comments)} comment (đánh số từ [1] đến [{len(comments)}]).\n"
        f"Gán nhãn sentiment, trả về JSON với ĐÚNG {len(comments)} phần tử:\n\n"
        f"{lines}\n\n"
        f'Output: {{"labels": ["label_1", "label_2", ..., "label_{len(comments)}"]}}'
    )

def parse_labels(raw: str, expected_count: int) -> list[str]:
    """Parse JSON response thành list nhãn. Xử lý nhiều format khác nhau."""
    raw = re.sub(r"```json|```", "", raw).strip()
    data = json.loads(raw)

    labels = None

    if isinstance(data, list):
        if data and isinstance(data[0], dict):
            # [{"label": "positive"}, ...] hoặc [{"sentiment": "positive"}, ...]
            key = next((k for k in data[0] if k in ("label", "sentiment", "labels")), None)
            labels = [item[key] for item in data] if key else [list(item.values())[0] for item in data]
        else:
            # ["positive", "negative", ...]
            labels = data

    elif isinstance(data, dict):
        # {"labels": [...]} hoặc {"sentiment": [...]}
        for key in ("labels", "sentiment", "results", "predictions"):
            val = data.get(key)
            if isinstance(val, list):
                labels = val
                break

        if labels is None:
            # {"1": "positive", "2": "negative", ...} — dict đánh số
            if all(isinstance(v, str) for v in data.values()):
                labels = list(data.values())
            else:
                # tìm list đầu tiên trong values
                labels = next((v for v in data.values() if isinstance(v, list)), None)

    if labels is None:
        raise ValueError(f"Không tìm được list nhãn. Raw: {raw[:200]}")

    labels = [str(l).lower().strip() for l in labels]
    labels = [l if l in VALID_LABELS else "neutral" for l in labels]

    # Xử lý lệch số lượng thay vì raise lỗi
    if len(labels) > expected_count:
        print(f"\n⚠️  parse_labels: cắt bớt {len(labels)} → {expected_count} nhãn")
        labels = labels[:expected_count]
    elif len(labels) < expected_count:
        print(f"\n⚠️  parse_labels: bổ sung neutral {len(labels)} → {expected_count} nhãn")
        labels += ["neutral"] * (expected_count - len(labels))

    return labels

# ─── GPT ──────────────────────────────────────────────────────────────────────
def label_batch_gpt(comments: list[str]) -> list[str]:
    """Gửi batch lên GPT, nhận về list nhãn."""
    from openai import OpenAI
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    raw = ""
    for attempt in range(MAX_RETRIES):
        try:
            response = client.chat.completions.create(
                model=OPENAI_MODEL,
                max_tokens=max(512, len(comments) * 20),  # ~20 tokens/nhãn
                temperature=0,
                response_format={"type": "json_object"},   # ép GPT luôn trả JSON hợp lệ
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user",   "content": build_user_prompt(comments)},
                ],
            )
            raw = response.choices[0].message.content.strip()
            return parse_labels(raw, len(comments))
        except Exception as e:
            print(f"\n⚠️  GPT attempt {attempt+1}/{MAX_RETRIES} lỗi: {e}")
            print(f"   Raw response: {raw[:300]!r}")
            if attempt < MAX_RETRIES - 1:
                time.sleep(2 ** attempt)
            else:
                print(f"⚠️  GPT batch thất bại hoàn toàn, fallback neutral")
                return ["neutral"] * len(comments)

# ─── Gemini ───────────────────────────────────────────────────────────────────
# Safety settings: tắt block để xử lý được comment chứa slang / chửi thề
GEMINI_SAFETY = [
    {"category": "HARM_CATEGORY_HATE_SPEECH",        "threshold": "BLOCK_NONE"},
    {"category": "HARM_CATEGORY_DANGEROUS_CONTENT",  "threshold": "BLOCK_NONE"},
    {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT",  "threshold": "BLOCK_NONE"},
    {"category": "HARM_CATEGORY_HARASSMENT",         "threshold": "BLOCK_NONE"},
]

def label_batch_gemini(comments: list[str]) -> list[str]:
    """Gửi batch lên Gemini, nhận về list nhãn."""
    import google.generativeai as genai
    genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
    model = genai.GenerativeModel(
        model_name=GEMINI_MODEL,
        system_instruction=SYSTEM_PROMPT,
        generation_config={
            "temperature": 0,
            "max_output_tokens": max(512, len(comments) * 20),
            # response_mime_type bỏ vì lite model không hỗ trợ
        },
    )

    raw = ""
    for attempt in range(MAX_RETRIES):
        try:
            response = model.generate_content(
                build_user_prompt(comments),
                safety_settings=GEMINI_SAFETY,
            )
            raw = response.text.strip()
            return parse_labels(raw, len(comments))
        except Exception as e:
            print(f"\n⚠️  Gemini attempt {attempt+1}/{MAX_RETRIES} lỗi: {e}")
            print(f"   Raw response: {raw[:300]!r}")
            if attempt < MAX_RETRIES - 1:
                time.sleep(2 ** attempt)
            else:
                print(f"⚠️  Gemini batch thất bại hoàn toàn, fallback neutral")
                return ["neutral"] * len(comments)

# ─── Agreement Check ──────────────────────────────────────────────────────────
def check_agreement(label_claude: str, label_gemini: str, label_gpt: str) -> int:
    """Trả về 1 nếu cả 3 mô hình cùng nhãn, ngược lại 0."""
    return 1 if label_claude == label_gemini == label_gpt else 0

# ─── Per-batch worker ─────────────────────────────────────────────────────────
def process_batch(
    batch_idx: int,
    batch_texts: list[str],
    batch_claude: list[str],
) -> tuple[int, list[str], list[str], list[int]]:
    """
    Xử lý một batch: gọi Gemini + GPT **song song** rồi tính agreement.
    Trả về (batch_idx, gemini_labels, gpt_labels, agreements).
    """
    with ThreadPoolExecutor(max_workers=2) as api_pool:
        fut_gemini = api_pool.submit(label_batch_gemini, batch_texts)
        fut_gpt    = api_pool.submit(label_batch_gpt,    batch_texts)
        batch_gemini = fut_gemini.result()
        batch_gpt    = fut_gpt.result()

    agreements = [
        check_agreement(
            c if not pd.isna(c) else "neutral",
            g,
            p,
        )
        for c, g, p in zip(batch_claude, batch_gemini, batch_gpt)
    ]
    return batch_idx, batch_gemini, batch_gpt, agreements

# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    missing = []
    if not os.getenv("OPENAI_API_KEY"):
        missing.append("OPENAI_API_KEY")
    if not os.getenv("GEMINI_API_KEY"):
        missing.append("GEMINI_API_KEY")
    if missing:
        print(f"❌ Thiếu biến môi trường trong .env: {', '.join(missing)}")
        return

    # Load file đã label bởi Claude
    df = pd.read_csv(INPUT_FILE, encoding="utf-8-sig")
    print(f"📂 Đọc {len(df):,} comments từ {INPUT_FILE}")

    # Đổi tên cột nhãn cũ sang sentiment_claude
    if "sentiment" in df.columns and "sentiment_claude" not in df.columns:
        df.rename(columns={"sentiment": "sentiment_claude"}, inplace=True)
        print("   ↳ Đổi tên cột 'sentiment' → 'sentiment_claude'")

    # Khởi tạo các cột mới nếu chưa có
    for col in ["sentiment_gemini", "sentiment_gpt", "agreement"]:
        if col not in df.columns:
            df[col] = None

    texts            = df["text"].tolist()
    labels_claude    = df["sentiment_claude"].tolist()
    labels_gemini    = df["sentiment_gemini"].tolist()
    labels_gpt       = df["sentiment_gpt"].tolist()
    labels_agreement = df["agreement"].tolist()

    # Resume: bỏ qua những row đã có cả gemini + gpt
    start = next(
        (i for i in range(len(texts))
         if pd.isna(labels_gemini[i]) or labels_gemini[i] is None
         or pd.isna(labels_gpt[i])    or labels_gpt[i]    is None),
        len(texts)
    )

    if start >= len(texts):
        print("✅ Đã re-label hết rồi!")
        _print_stats(df)
        return

    print(f"🚀 Bắt đầu từ comment #{start + 1}")
    print(f"   GPT   model : {OPENAI_MODEL}")
    print(f"   Gemini model: {GEMINI_MODEL}")
    print(f"   Batch size  : {BATCH_SIZE}")
    print(f"   Max workers : {MAX_WORKERS}  (batch song song)")
    print(f"   (Gemini + GPT chạy song song trong mỗi batch)")

    # Chia danh sách batch cần xử lý
    batches = []
    for i in range(start, len(texts), BATCH_SIZE):
        b_texts  = texts[i: i + BATCH_SIZE]
        b_claude = labels_claude[i: i + BATCH_SIZE]
        batches.append((i, b_texts, b_claude))

    pbar = tqdm(total=len(texts) - start, desc="Re-labeling", unit="comment")

    def _checkpoint(df_ref: pd.DataFrame):
        """Lưu CSV checkpoint thread-safe."""
        with _save_lock:
            df_ref["sentiment_gemini"] = labels_gemini
            df_ref["sentiment_gpt"]    = labels_gpt
            df_ref["agreement"]        = labels_agreement
            df_ref.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = {
            pool.submit(process_batch, i, b_texts, b_claude): (i, len(b_texts))
            for i, b_texts, b_claude in batches
        }

        for fut in as_completed(futures):
            batch_start, batch_len = futures[fut]
            try:
                _, b_gemini, b_gpt, b_agree = fut.result()
            except Exception as e:
                print(f"\n❌ Batch tại index {batch_start} lỗi nghiêm trọng: {e}")
                b_gemini = ["neutral"] * batch_len
                b_gpt    = ["neutral"] * batch_len
                b_agree  = [0]         * batch_len

            # Ghi kết quả vào list chung (thread-safe vì mỗi batch ghi vùng index riêng)
            for j in range(batch_len):
                idx = batch_start + j
                labels_gemini[idx]    = b_gemini[j]
                labels_gpt[idx]       = b_gpt[j]
                labels_agreement[idx] = b_agree[j]

            _checkpoint(df)
            pbar.update(batch_len)
            time.sleep(SLEEP)

    pbar.close()

    # Lưu lần cuối
    df["sentiment_gemini"] = labels_gemini
    df["sentiment_gpt"]    = labels_gpt
    df["agreement"]        = labels_agreement
    df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")

    _print_stats(df)


def _print_stats(df: pd.DataFrame):
    print(f"\n{'='*55}")
    print(f"✅ XONG! {len(df):,} comments đã re-label")

    if "agreement" in df.columns:
        agree_count    = (df["agreement"] == 1).sum()
        disagree_count = (df["agreement"] == 0).sum()
        print(f"\n📊 Tình trạng đồng thuận (cột: agreement):")
        print(f"   1 (đồng thuận)    : {agree_count:5,} ({agree_count/len(df)*100:.1f}%)")
        print(f"   0 (không đồng thuận): {disagree_count:5,} ({disagree_count/len(df)*100:.1f}%)")

    print(f"\n📊 Phân bổ nhãn theo từng mô hình:")
    for col in ["sentiment_claude", "sentiment_gemini", "sentiment_gpt"]:
        if col not in df.columns:
            continue
        dist = df[col].value_counts()
        print(f"\n  [{col}]")
        for label, count in dist.items():
            pct = count / len(df) * 100
            print(f"   {label:10s}: {count:5,} ({pct:5.1f}%)")

    print(f"\n💾 File: {OUTPUT_FILE}")

    # Trích xuất 70% sample từ nhóm không đồng thuận nhưng có 2/3 model giống nhau
    sample_two_model_agree(df)


def sample_two_model_agree(
    df: pd.DataFrame,
    frac: float = 0.85,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Tìm các row không đồng thuận (agreement == 0) mà đúng 2 trong 3 model
    (Claude, Gemini, GPT) cho cùng nhãn, rồi lấy `frac`*100% ngẫu nhiên.

    Cột `two_model_pair` ghi lại cặp model đồng ý (ví dụ: "claude_gemini").
    Kết quả lưu ra SAMPLE_FILE.

    Returns
    -------
    pd.DataFrame  — tập sample (có thể rỗng nếu không có row nào thoả điều kiện).
    """
    required_cols = {"sentiment_claude", "sentiment_gemini", "sentiment_gpt", "agreement"}
    if not required_cols.issubset(df.columns):
        missing = required_cols - set(df.columns)
        print(f"\n⚠️  sample_two_model_agree: thiếu cột {missing}, bỏ qua.")
        return pd.DataFrame()

    # --- 1. Lọc ra các row không đồng thuận ---
    disagree_df = df[df["agreement"] == 0].copy()

    if disagree_df.empty:
        print("\n✅ Không có row nào không đồng thuận — không cần sample.")
        return pd.DataFrame()

    # --- 2. Xác định cặp nào đồng ý ---
    def _pair_label(row) -> tuple[str | None, str | None]:
        """Trả về (pair_name, nhãn_chung) nếu đúng 2 model đồng ý, ngược lại (None, None)."""
        c = row["sentiment_claude"]
        g = row["sentiment_gemini"]
        p = row["sentiment_gpt"]

        # Chuẩn hoá NaN thành chuỗi rỗng để so sánh an toàn
        c = str(c).lower().strip() if not pd.isna(c) else ""
        g = str(g).lower().strip() if not pd.isna(g) else ""
        p = str(p).lower().strip() if not pd.isna(p) else ""

        if c == g and c != p and c != "":
            return "claude_gemini", c
        if c == p and c != g and c != "":
            return "claude_gpt", c
        if g == p and g != c and g != "":
            return "gemini_gpt", g
        return None, None  # cả 3 khác nhau hoặc không có cặp hợp lệ

    pairs = disagree_df.apply(_pair_label, axis=1)
    disagree_df["two_model_pair"]  = [x[0] for x in pairs]
    disagree_df["two_model_label"] = [x[1] for x in pairs]

    # Chỉ giữ những row có đúng 2 model đồng ý
    two_agree_df = disagree_df[disagree_df["two_model_pair"].notna()].copy()

    if two_agree_df.empty:
        print("\n⚠️  Không có row nào có đúng 2 model đồng ý — không tạo sample.")
        return pd.DataFrame()

    print(f"\n{'='*55}")
    print(f"🔍 Phân tích nhóm không đồng thuận nhưng 2/3 model giống nhau:")
    print(f"   Tổng không đồng thuận       : {len(disagree_df):,}")
    print(f"   Trong đó đúng 2 model đồng ý: {len(two_agree_df):,}")

    # Thống kê theo cặp
    pair_counts = two_agree_df["two_model_pair"].value_counts()
    print(f"\n   Phân bổ theo cặp đồng ý:")
    for pair, cnt in pair_counts.items():
        print(f"     {pair:20s}: {cnt:5,} ({cnt/len(two_agree_df)*100:.1f}%)")

    # --- 3. Lấy 70% ngẫu nhiên ---
    sample_df = two_agree_df.sample(frac=frac, random_state=random_state)
    print(f"\n   ✂️  Lấy {frac*100:.0f}% ngẫu nhiên → {len(sample_df):,} rows")

    # --- 4. Lưu file ---
    sample_df.to_csv(SAMPLE_FILE, index=False, encoding="utf-8-sig")
    print(f"   💾 Đã lưu sample → {SAMPLE_FILE}")

    return sample_df


# ─── Majority Vote ────────────────────────────────────────────────────────────
def majority_vote(row) -> str:
    """
    Tổng hợp nhãn từ 3 model bằng majority voting.
    - Nếu cả 3 đồng thuận → lấy nhãn đó.
    - Nếu 2/3 đồng ý → lấy nhãn của cặp đa số.
    - Nếu cả 3 khác nhau → ưu tiên: negative > positive > neutral
      (tránh bỏ sót cảm xúc tiêu cực).
    """
    labels = []
    for col in ("sentiment_claude", "sentiment_gemini", "sentiment_gpt"):
        val = row.get(col, None)
        if pd.isna(val) or str(val).strip() == "":
            labels.append("neutral")
        else:
            labels.append(str(val).lower().strip())

    # Đếm tần suất
    from collections import Counter
    counts = Counter(labels)
    top_label, top_count = counts.most_common(1)[0]

    if top_count >= 2:
        return top_label

    # Cả 3 khác nhau — áp dụng ưu tiên
    priority = ("negative", "positive", "neutral")
    for p in priority:
        if p in labels:
            return p
    return "neutral"


def add_sentiment_column(df: pd.DataFrame) -> pd.DataFrame:
    """Thêm / cập nhật cột `sentiment` bằng majority voting từ 3 model."""
    df["sentiment"] = df.apply(majority_vote, axis=1)
    dist = df["sentiment"].value_counts()
    print(f"\n🗳️  Cột `sentiment` (majority voting):")
    for label, cnt in dist.items():
        print(f"   {label:10s}: {cnt:5,} ({cnt/len(df)*100:.1f}%)")
    return df


# ─── Sample-only mode ─────────────────────────────────────────────────────────
def run_sample_only(input_path: str):
    """
    Đọc file đã re-label, tạo cột `sentiment` (majority voting),
    lưu lại file gốc, rồi chạy sample_two_model_agree().
    """
    if not os.path.exists(input_path):
        print(f"❌ Không tìm thấy file: {input_path}")
        return

    df = pd.read_csv(input_path, encoding="utf-8-sig")
    print(f"📂 Đọc {len(df):,} rows từ {input_path}")

    required = {"sentiment_claude", "sentiment_gemini", "sentiment_gpt"}
    missing_cols = required - set(df.columns)
    if missing_cols:
        print(f"❌ File thiếu cột: {missing_cols}")
        return

    # Thêm / cập nhật cột sentiment tổng hợp
    df = add_sentiment_column(df)

    # Lưu lại file gốc với cột sentiment mới
    df.to_csv(input_path, index=False, encoding="utf-8-sig")
    print(f"💾 Đã lưu lại {input_path} (có cột sentiment)")

    # Chạy sampling
    sample_two_model_agree(df)


# ─── Entry point ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Re-label sentiment với Gemini + GPT, hoặc chỉ filter & lấy 70% sample."
    )
    parser.add_argument(
        "--sample-only",
        action="store_true",
        help="Bỏ qua re-labeling, chỉ tạo cột sentiment và lấy 70%% sample từ file đã có nhãn.",
    )
    parser.add_argument(
        "--input",
        default=OUTPUT_FILE,
        metavar="FILE",
        help=f"File CSV đầu vào cho --sample-only (mặc định: {OUTPUT_FILE}).",
    )
    args = parser.parse_args()

    if args.sample_only:
        run_sample_only(args.input)
    else:
        main()
