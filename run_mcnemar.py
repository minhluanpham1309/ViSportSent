"""
run_mcnemar.py
─────────────────────────────────────────────────────────────────────────
Tính kiểm định McNemar (hiệu chỉnh liên tục Yates) cho chênh lệch
giữa PhoBERT-large và PhoBERT-base-v2 trên tập test ViSPortSent.

Mặc định tải dataset trực tiếp từ HuggingFace (`LHUThacSi/ViSPortSent`)
và dùng split test có sẵn — không cần CSV đầu vào. Khi dataset trên HF
không có split test riêng, script tái lập split 80/10/10 với seed 42
từ split mặc định.

Cài đặt:
    pip install transformers datasets torch pandas scikit-learn statsmodels tqdm

Chạy mặc định (Colab/máy có GPU):
    python run_mcnemar.py

Tuỳ chọn:
    python run_mcnemar.py --hf_dataset LHUThacSi/ViSPortSent --split test
    python run_mcnemar.py --csv combined_dataset_merged_v1_final.csv      # fallback offline
    HF_TOKEN=hf_xxx python run_mcnemar.py                                 # nếu repo private

Đầu ra:
    - In contingency table 2×2, χ² (Yates), p-value, accuracy mỗi mô hình
    - mcnemar_results.json   : các con số để dán vào bản thảo
    - mcnemar_predictions.csv: dự đoán cấp câu của hai mô hình + nhãn vàng
"""
import argparse
import json
import os
import sys
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from statsmodels.stats.contingency_tables import mcnemar
from tqdm.auto import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# ── Cấu hình ─────────────────────────────────────────────────────────────────
SEED        = 42
TRAIN_RATIO = 0.80
VAL_RATIO   = 0.10  # phần còn lại 0.10 cho test
MAX_LEN     = 128
BATCH_SIZE  = 64

ID2LABEL = {0: "negative", 1: "neutral", 2: "positive"}
LABEL2ID = {v: k for k, v in ID2LABEL.items()}

HF_DATASET = "LHUThacSi/ViSPortSent"
LARGE_REPO = "LHUThacSi/phobert-mu-sentiment"          # PhoBERT-large fine-tuned
BASE_REPO  = "LHUThacSi/phobert-base-v2-mu-sentiment"  # PhoBERT-base-v2 fine-tuned


# ── Loader: ưu tiên HuggingFace Hub ──────────────────────────────────────────
def load_test_set_from_hf(repo: str, split_name: str, hf_token: str = None) -> pd.DataFrame:
    """Tải dataset từ HuggingFace Hub và trả về DataFrame split đã chọn."""
    from datasets import load_dataset, get_dataset_split_names

    kwargs = {"token": hf_token} if hf_token else {}
    available = get_dataset_split_names(repo, **kwargs)
    print(f"HF dataset {repo}: splits = {available}")

    if split_name in available:
        ds = load_dataset(repo, split=split_name, **kwargs)
        print(f"→ Dùng split '{split_name}' có sẵn từ HF, n = {len(ds):,}")
        return ds.to_pandas()

    # Không có split test riêng → tái lập 80/10/10 từ split mặc định
    fallback = "train" if "train" in available else available[0]
    ds = load_dataset(repo, split=fallback, **kwargs)
    print(f"→ HF không có split '{split_name}'; tái lập 80/10/10 từ '{fallback}' "
          f"(n = {len(ds):,}, seed = {SEED})")
    return reproduce_split(ds.to_pandas())


def load_test_set_from_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig")
    print(f"CSV {path}: n = {len(df):,}")
    return reproduce_split(df)


def reproduce_split(df: pd.DataFrame) -> pd.DataFrame:
    """Tái lập split 80/10/10 với seed 42 trùng với notebook MU_Sentiment_v5."""
    df = df.dropna(subset=["text", "sentiment"]).copy()
    df = df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    n = len(df)
    n_train = int(n * TRAIN_RATIO)
    n_val   = int(n * VAL_RATIO)
    df_test = df.iloc[n_train + n_val:].reset_index(drop=True)
    print(f"  → reproduced test split, n_test = {len(df_test):,}")
    return df_test


# ── Inference ────────────────────────────────────────────────────────────────
def predict(repo: str, texts: List[str], hf_token: str = None) -> np.ndarray:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n→ Loading {repo} on {device}")
    kwargs = {"token": hf_token} if hf_token else {}
    tok = AutoTokenizer.from_pretrained(repo, **kwargs)
    mdl = AutoModelForSequenceClassification.from_pretrained(repo, **kwargs).to(device)
    mdl.eval()

    preds = np.empty(len(texts), dtype=np.int64)
    with torch.no_grad():
        for i in tqdm(range(0, len(texts), BATCH_SIZE), desc=repo.split("/")[-1]):
            batch = [str(t) for t in texts[i:i + BATCH_SIZE]]
            enc = tok(batch, max_length=MAX_LEN, padding="max_length",
                      truncation=True, return_tensors="pt").to(device)
            logits = mdl(**enc).logits
            preds[i:i + len(batch)] = torch.argmax(logits, dim=1).cpu().numpy()

    del mdl
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return preds


# ── McNemar test ─────────────────────────────────────────────────────────────
def mcnemar_test(y_true: np.ndarray, y_a: np.ndarray, y_b: np.ndarray,
                 name_a: str, name_b: str) -> dict:
    correct_a = (y_a == y_true)
    correct_b = (y_b == y_true)

    a = int(( correct_a &  correct_b).sum())  # both correct
    b = int(( correct_a & ~correct_b).sum())  # only A correct
    c = int((~correct_a &  correct_b).sum())  # only B correct
    d = int((~correct_a & ~correct_b).sum())  # both wrong

    print("\n─── Contingency table ──────────────────────────────────────")
    print(f"                | {name_b}=correct | {name_b}=wrong")
    print(f" {name_a}=correct |  {a:>6}        |  {b:>6}")
    print(f" {name_a}=wrong   |  {c:>6}        |  {d:>6}")
    print(f"Total n = {a + b + c + d}")

    res_yates = mcnemar([[a, b], [c, d]], exact=False, correction=True)
    res_exact = mcnemar([[a, b], [c, d]], exact=True)

    print("\n─── McNemar test ───────────────────────────────────────────")
    print(f"  χ² (Yates continuity)  = {res_yates.statistic:.4f}")
    print(f"  p-value (χ², df=1)     = {res_yates.pvalue:.6g}")
    print(f"  p-value (exact binom)  = {res_exact.pvalue:.6g}")

    acc_a = (a + b) / (a + b + c + d)
    acc_b = (a + c) / (a + b + c + d)
    print(f"\n  Accuracy {name_a}: {acc_a:.4f}")
    print(f"  Accuracy {name_b}: {acc_b:.4f}")
    print(f"  Net correct difference (c − b) = {c - b}")

    return {
        "n":           a + b + c + d,
        "a_both_ok":   a,
        "b_only_A_ok": b,
        "c_only_B_ok": c,
        "d_both_wrong": d,
        "chi2_yates":  float(res_yates.statistic),
        "p_chi2":      float(res_yates.pvalue),
        "p_exact":     float(res_exact.pvalue),
        "acc_A":       float(acc_a),
        "acc_B":       float(acc_b),
    }


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hf_dataset", default=HF_DATASET,
                    help=f"HuggingFace dataset id (mặc định {HF_DATASET})")
    ap.add_argument("--split", default="test",
                    help="tên split test trên HF (mặc định 'test')")
    ap.add_argument("--csv", default=None,
                    help="fallback CSV cục bộ nếu không tải được từ HF")
    ap.add_argument("--hf_token", default=os.environ.get("HF_TOKEN"),
                    help="HF token (nếu repo private)")
    ap.add_argument("--save",     default="mcnemar_results.json")
    ap.add_argument("--pred_csv", default="mcnemar_predictions.csv")
    args = ap.parse_args()

    # 1) Tải tập test ─────────────────────────────────────────────────────────
    df_test = None
    if args.csv:
        print(f"Sử dụng CSV cục bộ theo --csv: {args.csv}")
        df_test = load_test_set_from_csv(args.csv)
    else:
        try:
            df_test = load_test_set_from_hf(args.hf_dataset, args.split, args.hf_token)
        except Exception as e:
            print(f"⚠ Không tải được từ HF ({e}); cần truyền --csv.")
            sys.exit(1)

    # 2) Chuẩn hoá cột ────────────────────────────────────────────────────────
    if "sentiment" not in df_test.columns:
        # Một số dataset HF có cột nhãn đặt tên 'label' hoặc 'labels'
        for alt in ("label", "labels", "sentiment_gold"):
            if alt in df_test.columns:
                df_test = df_test.rename(columns={alt: "sentiment"})
                break

    df_test = df_test.dropna(subset=["text", "sentiment"]).reset_index(drop=True)
    # Chuyển sentiment về chuỗi (đôi khi HF lưu số nguyên 0/1/2)
    if pd.api.types.is_integer_dtype(df_test["sentiment"]):
        df_test["sentiment"] = df_test["sentiment"].map(ID2LABEL)

    y_true = np.array([LABEL2ID[s] for s in df_test["sentiment"]])
    texts  = df_test["text"].astype(str).tolist()
    print(f"\nTest set: n = {len(texts):,}; label dist = "
          f"{dict(pd.Series(df_test['sentiment']).value_counts())}")

    # 3) Inference hai mô hình ────────────────────────────────────────────────
    y_large = predict(LARGE_REPO, texts, args.hf_token)
    y_base  = predict(BASE_REPO,  texts, args.hf_token)

    # 4) Sanity-check macro-F1 (so với bản nháp: 0,8001 vs 0,8074) ─────────────
    f1_large = f1_score(y_true, y_large, average="macro")
    f1_base  = f1_score(y_true, y_base,  average="macro")
    print(f"\nMacro-F1 PhoBERT-large    = {f1_large:.4f} (kỳ vọng ≈ 0.8001)")
    print(f"Macro-F1 PhoBERT-base-v2 = {f1_base:.4f} (kỳ vọng ≈ 0.8074)")
    print(f"Δ macro-F1                = {f1_base - f1_large:+.4f}")

    # 5) McNemar ──────────────────────────────────────────────────────────────
    result = mcnemar_test(y_true, y_large, y_base, "PhoBERT-large", "PhoBERT-base-v2")
    result["macro_F1_large"] = float(f1_large)
    result["macro_F1_base"]  = float(f1_base)
    result["delta_macro_F1"] = float(f1_base - f1_large)
    result["hf_dataset"]     = args.hf_dataset
    result["split"]          = args.split if not args.csv else f"reproduced from {args.csv}"

    # 6) Lưu artefact ─────────────────────────────────────────────────────────
    pd.DataFrame({
        "text":                  texts,
        "gold":                  [ID2LABEL[i] for i in y_true],
        "pred_phobert_large":    [ID2LABEL[i] for i in y_large],
        "pred_phobert_base_v2":  [ID2LABEL[i] for i in y_base],
    }).to_csv(args.pred_csv, index=False, encoding="utf-8-sig")

    with open(args.save, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(f"\n✓ Đã lưu {args.save} và {args.pred_csv}")
    print("\nDán nguyên block sau vào bản thảo (Results, tiểu mục f):")
    print("=" * 70)
    print(
        f"Trên n = {result['n']:,} mẫu kiểm tra, contingency table cho cặp "
        f"(PhoBERT-large, PhoBERT-base-v2) là: cả hai đúng a = {result['a_both_ok']:,}; "
        f"chỉ PhoBERT-large đúng b = {result['b_only_A_ok']:,}; "
        f"chỉ PhoBERT-base-v2 đúng c = {result['c_only_B_ok']:,}; "
        f"cả hai sai d = {result['d_both_wrong']:,}. "
        f"Thống kê McNemar với hiệu chỉnh Yates: χ² = {result['chi2_yates']:.4f}, "
        f"p = {result['p_chi2']:.4g} (kiểm định nhị thức chính xác: p = {result['p_exact']:.4g}). "
        f"Chênh lệch macro-F1 (PhoBERT-base-v2 − PhoBERT-large) = {result['delta_macro_F1']:+.4f}."
    )
    print("=" * 70)


if __name__ == "__main__":
    main()
