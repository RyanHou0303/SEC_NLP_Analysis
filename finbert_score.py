# pipelines/finbert_score.py
import os, re, json, glob, argparse
from datetime import datetime
from typing import List, Dict, Optional

import polars as pl
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ----------------------- 默认配置（可被命令行覆盖） -----------------------
PARSED_DIR    = "data/edgar/parsed"
OUT_DIR       = "data/edgar/paragraph_scores"
FINBERT_MODEL = "yiyanghkust/finbert-tone"
BATCH_SIZE    = 32
MIN_LEN       = 50        # 非 1A 段落最小长度
MIN_LEN_1A    = 10        # 1A 段落最小长度（10-Q 常见一句话）
MAX_LEN       = 384       # tokenizer max_length（可改 256/384/512）
WINDOW        = False     # 是否启用滑窗（长段文本更稳，略慢）
WINDOW_STRIDE = 128       # 滑窗步长
FILTER_NOISY  = True      # 过滤“噪音段落”（表格/极短/数字占比高）

UNCERTAINTY_KWS = (
    "uncertain", "uncertainty", "volatility", "risk", "risks",
    "variability", "unpredictable", "fluctuation", "fluctuations"
)

# ------------------------------- helpers -------------------------------------
def month_from_acceptance(s: Optional[str]) -> Optional[str]:
    if not s:
        return None
    s = s.replace("T", " ").replace("Z", "")
    try:
        dt = datetime.fromisoformat(s.strip())
        return dt.strftime("%Y-%m")
    except Exception:
        return s[:7]

RE_LET = re.compile(r"[A-Za-z]")
RE_DIG = re.compile(r"\d")

def keep_paragraph(p: str) -> bool:
    """轻量过滤：太短/数字占比过高/疑似表格的段落剔除。"""
    if not FILTER_NOISY:
        return True
    txt = (p or "").strip()
    if len(txt) < 20:
        return False
    letters = len(RE_LET.findall(txt))
    digits  = len(RE_DIG.findall(txt))
    if letters < 20:
        return False
    if digits / max(1, letters + digits) > 0.40:
        return False
    return True

def load_paragraph_rows(parsed_dir: str) -> pl.DataFrame:
    rows: List[Dict] = []
    for fp in glob.glob(f"{parsed_dir}/**/*.jsonl", recursive=True):
        with open(fp, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                r = json.loads(line)
                para = (r.get("paragraph") or "").strip()
                sec  = (r.get("section") or "").strip()
                min_len = MIN_LEN_1A if sec.upper().startswith("1A") else MIN_LEN
                if len(para) < min_len:
                    continue
                if not keep_paragraph(para):
                    continue
                rows.append({
                    "cik": int(r["cik"]),
                    "ticker": r.get("ticker"),
                    "accession": r["accession"],
                    "section": sec,  # "1A" 或 "7"（10-Q 可能是 "2"）
                    "acceptance_datetime": r.get("acceptance_datetime"),
                    "paragraph": para,
                    "char_len": int(r.get("char_len", len(para))),
                })
    if not rows:
        return pl.DataFrame(schema={
            "cik": pl.Int64, "ticker": pl.Utf8, "accession": pl.Utf8,
            "section": pl.Utf8, "acceptance_datetime": pl.Utf8,
            "paragraph": pl.Utf8, "char_len": pl.Int64
        })
    return pl.DataFrame(rows)

def resolve_label_indices(model) -> tuple[int, int, int, dict]:
    """根据模型 config 动态解析 neg/neu/pos 的下标（避免顺序写死）。"""
    id2label = getattr(model.config, "id2label", None) or {}
    id2label = {int(i): s.lower() for i, s in id2label.items()}
    if not id2label:  # 兜底：部分模型只给 label2id
        l2i = getattr(model.config, "label2id", {})
        id2label = {int(i): k.lower() for k, i in l2i.items()}
    idx_neg = [i for i, s in id2label.items() if "neg" in s][0]
    idx_neu = [i for i, s in id2label.items() if "neu" in s or "neutral" in s][0]
    idx_pos = [i for i, s in id2label.items() if "pos" in s][0]
    return idx_neg, idx_neu, idx_pos, id2label

def _softmax_logits(logits):
    return torch.softmax(logits, dim=-1).detach().cpu().numpy()

def finbert_score_batch(
    texts: List[str], tokenizer, model, device: str,
    idx_neg: int, idx_neu: int, idx_pos: int,
    bs: int, max_length: int, window: bool, stride: int
) -> pl.DataFrame:
    """对文本列表跑 FinBERT：返回 neg/neu/pos 概率与 score=pos-neg。"""
    all_neg, all_neu, all_pos = [], [], []
    model.eval()
    with torch.no_grad():
        if not window:
            for i in range(0, len(texts), bs):
                batch = texts[i:i+bs]
                enc = tokenizer(batch, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
                enc = {k: v.to(device) for k, v in enc.items()}
                probs = _softmax_logits(model(**enc).logits)
                for p in probs:
                    all_neg.append(float(p[idx_neg]))
                    all_neu.append(float(p[idx_neu]))
                    all_pos.append(float(p[idx_pos]))
        else:
            for t in texts:
                enc_full = tokenizer(t, truncation=False, return_tensors="pt")
                ids = enc_full["input_ids"][0]
                if ids.size(0) <= max_length:
                    enc = tokenizer(t, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
                    enc = {k: v.to(device) for k, v in enc.items()}
                    p = _softmax_logits(model(**enc).logits)[0]
                else:
                    probs_list = []
                    start = 0
                    while start < ids.size(0):
                        end = min(start + max_length, ids.size(0))
                        chunk = ids[start:end].unsqueeze(0)
                        enc = {
                            "input_ids": chunk.to(device),
                            "attention_mask": torch.ones_like(chunk).to(device)
                        }
                        probs_list.append(_softmax_logits(model(**enc).logits)[0])
                        if end == ids.size(0): break
                        start += max(1, stride)
                    p = torch.tensor(probs_list).float().mean(dim=0).tolist()
                all_neg.append(float(p[idx_neg]))
                all_neu.append(float(p[idx_neu]))
                all_pos.append(float(p[idx_pos]))
    score = [p - n for p, n in zip(all_pos, all_neg)]
    return pl.DataFrame({"finbert_neg": all_neg, "finbert_neu": all_neu, "finbert_pos": all_pos, "score": score})

def uncertainty_density(text: str, length: int) -> float:
    """每千字不确定性关键词命中率。"""
    if not text or length <= 0:
        return 0.0
    t = text.lower()
    cnt = sum(t.count(kw) for kw in UNCERTAINTY_KWS)
    return 1000.0 * cnt / max(1, length)

def diagnose_paragraph_level(df: pl.DataFrame):
    if df.height == 0:
        print("[diag] empty paragraph df"); return
    print(
        "\n[diagnose] paragraph-level distribution:\n",
        df.select([
            pl.col("finbert_neg").mean().alias("neg_mean"),
            pl.col("finbert_neu").mean().alias("neu_mean"),
            pl.col("finbert_pos").mean().alias("pos_mean"),
            pl.col("finbert_pos").quantile(0.1).alias("pos_p10"),
            pl.col("finbert_pos").quantile(0.5).alias("pos_p50"),
            pl.col("finbert_pos").quantile(0.9).alias("pos_p90"),
        ])
    )

# ---------------------------------- main -------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parsed_dir", default=PARSED_DIR)
    ap.add_argument("--out_dir",    default=OUT_DIR)
    ap.add_argument("--model",      default=FINBERT_MODEL)
    ap.add_argument("--bs",         type=int, default=BATCH_SIZE)
    ap.add_argument("--maxlen",     type=int, default=MAX_LEN)
    ap.add_argument("--window",     action="store_true", default=WINDOW)
    ap.add_argument("--stride",     type=int, default=WINDOW_STRIDE)
    ap.add_argument("--no-filter",  action="store_true", help="禁用段落过滤")
    ap.add_argument("--debug",      action="store_true", help="打印 id2label/样例/分布诊断")
    args = ap.parse_args()

    global FILTER_NOISY
    FILTER_NOISY = not args.no_filter

    os.makedirs(args.out_dir, exist_ok=True)

    df = load_paragraph_rows(args.parsed_dir)
    if df.height == 0:
        print("No paragraphs found. Run pipelines/parse_items.py first.")
        return

    # 规范 month & section；10-Q 的 Item 2 → "7"
    df = df.with_columns([
        pl.col("acceptance_datetime").map_elements(month_from_acceptance, return_dtype=pl.Utf8).alias("month"),
        pl.col("section").cast(pl.Utf8)
            .str.replace_all(r"\s+", "")
            .str.replace_all(r"[^\w]", "")
            .str.to_uppercase()
            .map_elements(lambda s: "7" if s == "2" else s, return_dtype=pl.Utf8)
            .alias("section")
    ]).drop_nulls(subset=["month"])

    # 加载模型 & 动态解析标签顺序
    device    = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model     = AutoModelForSequenceClassification.from_pretrained(args.model).to(device)
    idx_neg, idx_neu, idx_pos, id2label = resolve_label_indices(model)
    print("FinBERT id2label:", id2label, "-> idx_neg/neu/pos =", idx_neg, idx_neu, idx_pos)

    # debug：三句 sanity test
    if args.debug:
        sents = [
            "We achieved record revenue growth and strong profitability.",
            "The company faces significant uncertainty and material risks.",
            "Our performance was stable with no material changes."
        ]
        enc = tokenizer(sents, padding=True, truncation=True, max_length=args.maxlen, return_tensors="pt")
        logits = model(**{k: v.to(device) for k, v in enc.items()}).logits
        probs  = torch.softmax(logits, dim=-1).detach().cpu().numpy()
        print("\n[sanity] test sentences:")
        for sent, p in zip(sents, probs):
            print("  -", sent, "->", {model.config.id2label[i]: float(p[i]) for i in range(len(p))})

    # FinBERT 打分
    scores = finbert_score_batch(
        df["paragraph"].to_list(), tokenizer, model, device,
        idx_neg, idx_neu, idx_pos,
        bs=args.bs, max_length=args.maxlen, window=args.window, stride=args.stride
    )
    df = pl.concat([df, scores], how="horizontal")

    if args.debug:
        diagnose_paragraph_level(df)

    # 不确定性密度
    df = df.with_columns(
        pl.struct(["paragraph", "char_len"]).map_elements(
            lambda s: uncertainty_density(s["paragraph"], s["char_len"]),
            return_dtype=pl.Float64
        ).alias("uncert_density")
    )

    # 段落权重：clip 上限 + sqrt，避免超长免责声明支配
    df = df.with_columns(
        pl.min_horizontal(pl.col("char_len"), pl.lit(1000))
          .cast(pl.Float64)
          .sqrt()
          .alias("w")
    )

    # 段落 -> 月度 (cik,ticker,month,section) 加权均值
    agg = (
        df.group_by(["cik", "ticker", "month", "section"])
          .agg([
              ((pl.col("score")       * pl.col("w")).sum() / pl.col("w").sum()).alias("sent_score"),
              ((pl.col("finbert_pos") * pl.col("w")).sum() / pl.col("w").sum()).alias("pos_mean"),
              ((pl.col("uncert_density") * pl.col("w")).sum() / pl.col("w").sum()).alias("uncert"),
          ])
          .sort(["cik", "month", "section"])
    )

    # 透视为宽表（1A -> RF_*；7/2 -> MDA_*）
    wide = agg.pivot(
        values=["sent_score", "pos_mean", "uncert"],
        index=["cik", "ticker", "month"],
        columns="section",
        aggregate_function="first"
    )
    rename_map = {
        "sent_score_1A": "RF_sent",
        "pos_mean_1A":   "RF_pos",
        "uncert_1A":     "RF_uncert",
        "sent_score_7":  "MDA_sent",
        "pos_mean_7":    "MDA_pos",
        "uncert_7":      "MDA_uncert",
        "sent_score_2":  "MDA_sent",   # 以防万一
        "pos_mean_2":    "MDA_pos",
        "uncert_2":      "MDA_uncert",
    }
    wide = wide.rename({k: v for k, v in rename_map.items() if k in wide.columns})

    # 兜底：确保列存在
    for c in ["RF_sent", "RF_pos", "RF_uncert", "MDA_sent", "MDA_pos", "MDA_uncert"]:
        if c not in wide.columns:
            wide = wide.with_columns(pl.lit(None).cast(pl.Float64).alias(c))

    # RF_sent 的 issuer 内环比
    wide = (wide.sort(["cik", "month"])
                .with_columns(
                    (pl.col("RF_sent") - pl.col("RF_sent").shift(1)).over("cik").alias("RF_sent_delta")
                ))

    # 分区写出
    for (m,), part in wide.group_by(["month"]):
        outp = f"{args.out_dir}/date={m}/scores.parquet"
        os.makedirs(os.path.dirname(outp), exist_ok=True)
        part.write_parquet(outp)
        print(f"Saved paragraph scores to {outp}")

if __name__ == "__main__":
    main()