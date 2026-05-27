"""
label_with_claude.py
─────────────────────
Dùng Claude API để tự động gán nhãn sentiment cho 1500 comment MU.

Cài đặt:
    pip install anthropic pandas tqdm python-dotenv

Cấu hình .env:
    ANTHROPIC_API_KEY=sk-ant-...
    (lấy tại https://console.anthropic.com → API Keys)

Chạy:
    python label_with_claude.py

Chi phí ước tính: ~$0.25–0.30 (khoảng 7,000–8,000 VNĐ) cho 1,500 comments
"""

import os
import time
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
import anthropic

load_dotenv()

# ─── Config ───────────────────────────────────────────────────────────────────
INPUT_FILE  = "mu_comments/mu_youtube_comments_50k.csv"
OUTPUT_FILE = "mu_comments/mu_youtube_comments_50k_labeled.csv"
MODEL       = "claude-haiku-4-5-20251001"  # nhanh + rẻ nhất, đủ dùng cho labeling
BATCH_SIZE  = 10    # số comment gửi 1 lần (tiết kiệm API call)
SLEEP       = 0.5   # giây giữa các batch
MAX_RETRIES = 3

# ─── Prompt ───────────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """Bạn là chuyên gia phân tích cảm xúc (sentiment analysis) cho comment bóng đá tiếng Việt về Manchester United.

Nhiệm vụ: Gán nhãn sentiment cho mỗi comment theo 3 nhãn:
- positive: cổ vũ, khen ngợi, vui mừng, hy vọng, tự hào về MU hoặc cầu thủ
- negative: chỉ trích, thất vọng, buồn, tức giận, chê bai MU hoặc cầu thủ  
- neutral: thông tin trung lập, hỏi đáp, không rõ cảm xúc

Quy tắc:
1. Chỉ trả về JSON, không giải thích thêm
2. Xét toàn bộ ngữ cảnh, kể cả slang (ví dụ "ra hang" = MU thua = negative, "bệu" = từ lóng chỉ MU)
3. Format: {"labels": ["positive", "negative", "neutral", ...]} theo đúng thứ tự input"""

def build_user_prompt(comments: list[str]) -> str:
    numbered = "\n".join(f"{i+1}. {c}" for i, c in enumerate(comments))
    return f"Gán nhãn sentiment cho {len(comments)} comment sau:\n\n{numbered}"

# ─── Claude API ───────────────────────────────────────────────────────────────
client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

def label_batch(comments: list[str]) -> list[str]:
    """Gửi 1 batch lên Claude, nhận về list nhãn."""
    import json, re

    for attempt in range(MAX_RETRIES):
        try:
            response = client.messages.create(
                model=MODEL,
                max_tokens=256,
                system=SYSTEM_PROMPT,
                messages=[{
                    "role": "user",
                    "content": build_user_prompt(comments)
                }]
            )
            raw = response.content[0].text.strip()

            # Parse JSON
            # Đôi khi model trả về ```json ... ``` → strip
            raw = re.sub(r"```json|```", "", raw).strip()
            data = json.loads(raw)
            labels = data["labels"]

            # Validate
            valid = {"positive", "negative", "neutral"}
            labels = [l if l in valid else "neutral" for l in labels]

            # Đảm bảo đúng số lượng
            if len(labels) != len(comments):
                raise ValueError(f"Số nhãn {len(labels)} ≠ số comment {len(comments)}")

            return labels

        except Exception as e:
            if attempt < MAX_RETRIES - 1:
                time.sleep(2 ** attempt)  # exponential backoff
            else:
                # Fallback: gán neutral nếu thất bại
                print(f"\n⚠️  Batch thất bại sau {MAX_RETRIES} lần: {e}")
                return ["neutral"] * len(comments)

# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    if not os.getenv("ANTHROPIC_API_KEY"):
        print("❌ Thiếu ANTHROPIC_API_KEY trong .env!")
        print("   Lấy tại: https://console.anthropic.com → API Keys")
        return

    # Load data
    df = pd.read_csv(INPUT_FILE, encoding="utf-8-sig")
    print(f"📂 Đọc {len(df):,} comments từ {INPUT_FILE}")

    # Resume nếu đã label một phần
    if "sentiment" in df.columns:
        done = df["sentiment"].notna().sum()
        print(f"   Resume: đã label {done:,} / {len(df):,}")
    else:
        df["sentiment"] = None

    texts  = df["text"].tolist()
    labels = df["sentiment"].tolist()

    # Tìm vị trí bắt đầu (resume)
    start = next((i for i, l in enumerate(labels) if pd.isna(l) or l is None), len(labels))
    if start >= len(texts):
        print("✅ Đã label hết rồi!")
        return

    print(f"🚀 Bắt đầu từ comment #{start+1}")
    print(f"   Model: {MODEL}")
    print(f"   Batch size: {BATCH_SIZE}")

    # Chia batch và label
    total_batches = (len(texts) - start + BATCH_SIZE - 1) // BATCH_SIZE
    pbar = tqdm(total=len(texts) - start, desc="Labeling", unit="comment")

    i = start
    while i < len(texts):
        batch_texts  = texts[i : i + BATCH_SIZE]
        batch_labels = label_batch(batch_texts)

        for j, lbl in enumerate(batch_labels):
            labels[i + j] = lbl

        # Save checkpoint mỗi batch
        df["sentiment"] = labels
        df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")

        pbar.update(len(batch_texts))
        i += BATCH_SIZE
        time.sleep(SLEEP)

    pbar.close()

    # ── Thống kê ─────────────────────────────────────────────────────────────
    df["sentiment"] = labels
    df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")

    dist = df["sentiment"].value_counts()
    print(f"\n{'='*45}")
    print(f"✅ XONG! Đã label {len(df):,} comments")
    print(f"\n📊 Phân bổ sentiment:")
    for label, count in dist.items():
        pct = count / len(df) * 100
        bar = "█" * int(pct / 2)
        print(f"   {label:10s}: {count:5,} ({pct:5.1f}%) {bar}")
    print(f"\n💾 File: {OUTPUT_FILE}")

if __name__ == "__main__":
    main()