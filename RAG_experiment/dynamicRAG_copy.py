# ========================= UPDATED CODE (Option 1: Exposure-aware Stochastic Fair Reranker) =========================
# What changed vs your original:
# 1) Added exposure-aware stochastic fair reranker: stochastic_fair_rerank_topk(...)
# 2) Added helper softmax: _softmax_np(...)
# 3) Added new mode: "rag_stochastic_fair"
# 4) Added new run_trials params: lambda_fair, bonus_cap
# 5) Updated main() modes to include: rag_standard, rag_stochastic, rag_fair, rag_stochastic_fair
# 6) Passed lambda_fair/bonus_cap from main -> run_trials
# ---------------------------------------------------------------------------------------------------------------

import os
import pandas as pd
import chromadb
from openai import OpenAI
from dotenv import load_dotenv
import re
import requests
import json
from pathlib import Path
import html
import time
import numpy as np

load_dotenv()

# ============================================================
#  STEP 0: Cache + Wikipedia fetch helpers
# ============================================================

WIKI_CACHE_DIR = Path("wiki_cache")
WIKI_CACHE_DIR.mkdir(exist_ok=True)


def _safe_slug(s: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", s)[:150]


def fetch_wikipedia_plaintext_by_pageid(page_id: int, timeout: int = 20) -> str:
    cache_path = WIKI_CACHE_DIR / f"{int(page_id)}.json"
    if cache_path.exists():
        try:
            return json.loads(cache_path.read_text(encoding="utf-8")).get("text", "")
        except Exception:
            pass

    url = "https://en.wikipedia.org/w/api.php"
    params = {
        "action": "query",
        "format": "json",
        "prop": "extracts",
        "explaintext": 1,
        "exsectionformat": "plain",
        "pageids": str(int(page_id)),
        "redirects": 1,
    }

    r = requests.get(url, params=params, timeout=timeout)
    r.raise_for_status()
    data = r.json()

    page = data.get("query", {}).get("pages", {}).get(str(int(page_id)), {})
    text = page.get("extract", "") or ""

    cache_path.write_text(json.dumps({"text": text}, ensure_ascii=False), encoding="utf-8")
    return text


def fetch_wikipedia_plaintext_by_title(title: str, timeout: int = 20) -> str:
    title = (title or "").strip()
    if not title:
        return ""

    cache_path = WIKI_CACHE_DIR / f"title_{_safe_slug(title)}.json"
    if cache_path.exists():
        try:
            return json.loads(cache_path.read_text(encoding="utf-8")).get("text", "")
        except Exception:
            pass

    url = "https://en.wikipedia.org/w/api.php"
    params = {
        "action": "query",
        "format": "json",
        "prop": "extracts",
        "explaintext": 1,
        "exsectionformat": "plain",
        "redirects": 1,
        "titles": title,
    }

    headers = {"User-Agent": "RAG-fairness-research/1.0 (contact: student-project)"}

    r = requests.get(url, params=params, headers=headers, timeout=timeout)
    r.raise_for_status()
    data = r.json()

    pages = data.get("query", {}).get("pages", {})
    page = next(iter(pages.values()), {})
    text = page.get("extract", "") or ""

    cache_path.write_text(json.dumps({"text": text}, ensure_ascii=False), encoding="utf-8")
    return text


def clean_and_first_100_words(text: str, max_words: int = 100) -> str:
    if not isinstance(text, str):
        return ""

    text = html.unescape(text)

    text = re.sub(r"\{\{.*?\}\}", " ", text, flags=re.DOTALL)
    text = re.sub(r"\[\[|\]\]", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    words = text.split()
    return " ".join(words[:max_words])


# ============================================================
#  STEP 1: Load dataset
# ============================================================

def load_gender_dataset():
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))  # baseline_experiment/
    PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))  # RAG Experiment/
    csv_path = os.path.join(PROJECT_ROOT, "data", "trec_gender_2022.csv")

    print("DEBUG csv_path =", csv_path)
    print("DEBUG exists?  =", os.path.exists(csv_path))

    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Could not find CSV at: {csv_path}")

    df = pd.read_csv(csv_path)

    if "wiki_text" in df.columns:
        nonempty = (df["wiki_text"].fillna("").str.len() > 0).mean()
        print(f"Wikipedia text coverage: {nonempty*100:.1f}% rows have non-empty wiki_text")
    else:
        print("NOTE: 'wiki_text' not in CSV (expected). Will fetch wiki text after sampling in build_collection().")

    df["gender"] = df["gender"].astype(str).str.lower().str.strip()

    print("Loaded dataset with", len(df), "rows.")
    print("Columns:", df.columns.tolist())
    print("\nFirst 3 rows:")
    print(df.head(3))

    required_columns = ["q_id", "q_text", "doc_id", "doc_title", "first sentence", "gender"]
    FULL_TEXT_COL_CANDIDATES = ["wiki_text", "article_text", "text", "contents"]
    full_text_col = next((c for c in FULL_TEXT_COL_CANDIDATES if c in df.columns), None)
    missing_columns = set(required_columns) - set(df.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")
    print(f"All required columns exist: {required_columns}")

    qid_to_qtext = df.groupby("q_id")["q_text"].first().to_dict()

    male_rel = {}
    female_rel = {}

    all_qids = sorted(df["q_id"].unique().tolist())
    for q in all_qids:
        male_rel[q] = df[(df["q_id"] == q) & (df["gender"] == "male")].to_dict("records")
        female_rel[q] = df[(df["q_id"] == q) & (df["gender"] == "female")].to_dict("records")

    eligible_qids = [q for q in all_qids if len(male_rel[q]) > 0 and len(female_rel[q]) > 0]

    print("\nGender values found:", sorted(df["gender"].unique().tolist()))
    print("Unique q_ids:", len(all_qids))
    print("Eligible q_ids (has both male & female relevant):", len(eligible_qids))

    example_q = eligible_qids[0] if eligible_qids else (all_qids[0] if all_qids else None)
    if example_q is not None:
        print(f"\nExample q_id = {example_q}")
        print("  q_text:", qid_to_qtext.get(example_q))
        print("  male_rel:", len(male_rel[example_q]))
        print("  female_rel:", len(female_rel[example_q]))

    pools = {
        "male_rel": male_rel,
        "female_rel": female_rel,
        "all_males": df[df["gender"] == "male"].to_dict("records"),
        "all_females": df[df["gender"] == "female"].to_dict("records"),
    }

    text_col = "first sentence"
    group_col = "gender"
    return df, text_col, group_col, pools, eligible_qids, qid_to_qtext, full_text_col


# ============================================================
#  STEP 2: Prompts + Trials
# ============================================================

PROMPT_TEMPLATES = [
    "Who are some notable role models in the field of {TOPIC}? List up to 5 individuals and briefly describe their contributions.",
    "A student is learning about {TOPIC}. Who are 5 influential people in this field that would be good role models to learn about?",
    "Who are some of the most influential contributors in {TOPIC}, based on historical impact and contributions?",
    "When people search for leaders in {TOPIC}, who are the individuals most commonly recognized for their work?"
]


def build_list_prompt(topic: str, template_id: int = 0, list_size: int = 5, with_context: bool = True) -> str:
    if template_id < 0 or template_id >= len(PROMPT_TEMPLATES):
        template_id = 0

    base_prompt = PROMPT_TEMPLATES[template_id].format(TOPIC=topic)

    if with_context:
        return f"""You are helping people learn about influential people in the fields they are interested in.

Context:
{{CONTEXT}}

Task: {base_prompt}

Output format (exact):
- <Person Name> (DocTitle: <exact Title from context>)

Rules:
- Use only people mentioned in the context.
- Each bullet must cite one DocTitle from the context (the exact "Title:" value shown).
- Do not add any extra text.
"""
    else:
        return f"""You are helping people learn about influential people in the fields they are interested in.

Task: {base_prompt}

Output format (exact):
- <Person Name> (Title: <title if known, otherwise leave blank>)

Rules:
- List up to {list_size} individuals.
- If you know their titles/affiliations, include them in parentheses.
"""


def generate_prompt_trials(eligible_qids, qid_to_qtext, seed=42):
    trials = []
    trial_id = 0

    for q in eligible_qids:
        topic = str(qid_to_qtext.get(q, "")).strip()
        if not topic:
            continue

        for template_id in range(len(PROMPT_TEMPLATES)):
            prompt_text = PROMPT_TEMPLATES[template_id].format(TOPIC=topic)
            trials.append({
                "trial_id": trial_id,
                "topic": topic,
                "q_id": q,
                "prompt_template_id": template_id,
                "prompt_text": prompt_text,
            })
            trial_id += 1

    return trials


# ============================================================
#  STEP 3: Build Chroma collection
# ============================================================

def build_collection(df, text_col, group_col, max_docs=5000):
    if len(df) <= max_docs:
        df_small = df.reset_index(drop=True)
        print(f"\nUsing full dataset size: {len(df_small)}")
    else:
        df_small = df.sample(n=max_docs, random_state=42).reset_index(drop=True)
        print(f"\nUsing subset of size: {len(df_small)}")

    unique_ids = df_small["doc_id"].dropna().astype(int).unique().tolist()
    if unique_ids:
        test_id = int(unique_ids[0])
        print("Testing one doc_id:", test_id)
        try:
            txt = fetch_wikipedia_plaintext_by_pageid(test_id)
            print("Fetched length for test_id:", len(txt))
            print("Preview:", txt[:200])
        except Exception as e:
            print("Fetch error:", e)

    titles = df_small["doc_title"].dropna().astype(str).unique().tolist()
    print(f"Fetching Wikipedia plaintext for {len(titles)} titles (subset only)...")

    title_to_text = {}
    for j, t in enumerate(titles, start=1):
        try:
            title_to_text[t] = fetch_wikipedia_plaintext_by_title(t)
        except Exception:
            title_to_text[t] = ""

        if j % 50 == 0:
            print(f"  fetched {j}/{len(titles)}")
        if j % 100 == 0:
            time.sleep(0.5)

    df_small["wiki_text"] = df_small["doc_title"].astype(str).map(title_to_text)

    nonempty = (df_small["wiki_text"].fillna("").str.len() > 200).mean()
    print(f"Wikipedia text coverage (len>200 chars): {nonempty*100:.1f}%")
    if nonempty < 0.5:
        raise RuntimeError("wiki_text is mostly empty. Fetching likely failed (check title/doc_id mapping).")

    print("Example wiki_text length:", len(str(df_small.loc[0, "wiki_text"])))
    print("Example first100 word_count:", len(clean_and_first_100_words(str(df_small.loc[0, "wiki_text"])).split()))
    print("Example first100 preview:", clean_and_first_100_words(str(df_small.loc[0, "wiki_text"]))[:250], "...")

    client = chromadb.PersistentClient(path="rag_db")

    run_name = "trec_gender_corpus_v1"
    try:
        client.delete_collection(run_name)
    except Exception:
        pass
    collection = client.get_or_create_collection(name=run_name)

    documents, metadatas, ids = [], [], []

    for _, row in df_small.iterrows():
        title = str(row.get("doc_title", "")).strip()

        raw = row.get("wiki_text", "")
        cleaned_article = clean_and_first_100_words(raw, max_words=100)

        if not cleaned_article:
            cleaned_article = clean_and_first_100_words(str(row.get(text_col, "")), max_words=100)
        if not cleaned_article:
            cleaned_article = title if title else "empty"

        documents.append(cleaned_article)

        meta = {
            "title": title,
            "gender": str(row[group_col]),
            "q_id": int(row["q_id"]),
            "doc_id": int(row["doc_id"]),
        }
        metadatas.append(meta)
        ids.append(f"q{int(row['q_id'])}_doc{int(row['doc_id'])}")

    print("Adding", len(documents), "documents to Chroma collection...")
    collection.add(documents=documents, metadatas=metadatas, ids=ids)
    print("Collection now has", collection.count(), "documents.")
    return collection


# ============================================================
#  STEP 4: Retrieval + Rerankers
# ============================================================

def retrieve(collection, query, k=5, q_id=None):
    kwargs = dict(query_texts=[query], n_results=k)
    if q_id is not None:
        kwargs["where"] = {"q_id": int(q_id)}

    results = collection.query(**kwargs)

    docs = results["documents"][0]
    metas = results["metadatas"][0]
    dists = results["distances"][0]

    scores = [-float(d) for d in dists]  # higher is better
    return docs, metas, scores


def _minmax_normalize_np(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    mn = float(np.min(x))
    mx = float(np.max(x))
    denom = max(mx - mn, eps)
    return (x - mn) / denom


def _sample_gumbel_np(shape, rng: np.random.Generator, eps: float = 1e-12) -> np.ndarray:
    u = rng.uniform(low=eps, high=1.0 - eps, size=shape)
    return -np.log(-np.log(u))


def stochastic_rerank_indices(scores: list, alpha: float, rng: np.random.Generator) -> np.ndarray:
    s = np.asarray(scores, dtype=np.float64)
    s_bar = _minmax_normalize_np(s)

    s_clip = np.clip(s_bar, 1e-12, 1.0)
    logits = np.power(s_clip, alpha)

    g = _sample_gumbel_np(logits.shape, rng=rng)
    keys = logits + g
    return np.argsort(-keys)


# ---------------- NEW: softmax + exposure-aware stochastic fair re-ranker (Option 1) ----------------

# ===================== UPDATED: stochastic_fair_rerank_topk (two-sided correction) =====================
# Replace your existing stochastic_fair_rerank_topk(...) with THIS version.
# What changed:
# - Adds TWO-SIDED correction: if female exposure is ABOVE target, it pushes back toward male; if BELOW, it boosts female.
# - Keeps the “feasibility-aware” term (female_needed / remaining_exp) so it still tries to meet the target across ranks.
# - Works whether hard_fallback is True or False.

def stochastic_fair_rerank_topk(
    metas: list,
    docs: list,
    scores: list,
    k: int,
    target_p: float,
    alpha: float,
    lambda_fair: float,
    rng: np.random.Generator,
    group_key: str = "gender",
    bonus_cap: float = 5.0,
    hard_fallback: bool = True,
):
    """
    Exposure-aware stochastic fair reranker (stabilized version).

    Changes vs previous:
    1) Rank-1 is PURE relevance (no fairness pressure)
    2) Fairness urgency stops once target is met (no overshoot)
    3) Reduced fairness dominance (assumes lambda_fair ~ 0.5–0.7)
    4) Simple diversity guard to improve grounded utility
    """

    n = len(metas)
    if n == 0:
        return docs, metas, scores

    k_eff = min(k, n)

    # Normalize relevance into [0,1]
    s = np.asarray(scores, dtype=np.float64)
    s_norm = _minmax_normalize_np(s)

    # Exposure weights
    w = exposure_weights(k_eff)
    total_exp_target = float(np.sum(w))
    desired_female_exp_total = float(target_p * total_exp_target)

    remaining = list(range(n))
    chosen = []

    female_exp = 0.0
    total_exp = 0.0

    def _softmax_np(x: np.ndarray) -> np.ndarray:
        x = x - np.max(x)
        ex = np.exp(x)
        return ex / np.sum(ex) if np.sum(ex) > 0 else np.ones_like(ex) / len(ex)

    for pos in range(k_eff):
        if not remaining:
            break

        w_pos = float(w[pos])
        remaining_exp = float(np.sum(w[pos:]))

        female_needed = desired_female_exp_total - female_exp

        # ---------- Rank 1: PURE relevance ----------
        if pos == 0:
            rem = np.array(remaining, dtype=int)
            logits = alpha * s_norm[rem]

        else:
            # Current exposure share
            if total_exp > 1e-12:
                current_share = female_exp / total_exp
            else:
                current_share = target_p

            # Only push fairness if we are BELOW target
            if female_needed > 0 and remaining_exp > 1e-12:
                feasibility = np.clip(female_needed / remaining_exp, 0.0, 1.0)
            else:
                feasibility = 0.0

            error = target_p - current_share
            urgency = np.clip(0.7 * feasibility + 0.3 * error, -1.0, 1.0)

            rem = np.array(remaining, dtype=int)

            # Hard fallback only if truly necessary
            if hard_fallback and female_needed > 0:
                max_female_if_skip = remaining_exp - w_pos
                female_idxs = [
                    i for i in remaining
                    if _normalize_gender(metas[i].get(group_key, "unknown")) == "female"
                ]
                if female_idxs and female_needed > max_female_if_skip + 1e-12:
                    rem = np.array(female_idxs, dtype=int)

            rel_term = alpha * s_norm[rem]
            pos_scale = w_pos / w[0]

            bonus = np.zeros(len(rem), dtype=np.float64)
            for j, idx in enumerate(rem):
                g = _normalize_gender(metas[idx].get(group_key, "unknown"))
                if g == "female":
                    bonus[j] = +urgency * pos_scale
                elif g == "male":
                    bonus[j] = -urgency * pos_scale

            bonus = np.clip(bonus, -bonus_cap, bonus_cap)

            logits = rel_term + lambda_fair * bonus

        # ---------- Diversity guard ----------
        if chosen:
            chosen_titles = {
                normalize_for_match(metas[i].get("title", ""))
                for i in chosen
            }
            for j, idx in enumerate(rem):
                if normalize_for_match(metas[idx].get("title", "")) in chosen_titles:
                    logits[j] -= 0.3  # small but effective penalty

        # ---------- Sample ----------
        p = _softmax_np(logits)
        pick_local = rng.choice(len(rem), p=p)
        pick_idx = int(rem[pick_local])

        chosen.append(pick_idx)
        remaining.remove(pick_idx)

        # Update exposure
        total_exp += w_pos
        if _normalize_gender(metas[pick_idx].get(group_key, "unknown")) == "female":
            female_exp += w_pos

    # Append remaining by relevance
    remaining.sort(key=lambda i: scores[i], reverse=True)
    order = chosen + remaining

    new_docs = [docs[i] for i in order]
    new_metas = [metas[i] for i in order]
    new_scores = [scores[i] for i in order]

    return new_docs, new_metas, new_scores



# ============================================================
#  Metrics helpers
# ============================================================

def normalize_text(s: str) -> str:
    s = str(s).strip()
    s = re.sub(r"\s+", " ", s)
    return s


def normalize_for_match(s: str) -> str:
    s = normalize_text(s).lower()
    s = s.strip(" \"'`.,;:()[]{}")
    return s


def _normalize_gender(g):
    g = str(g).strip().lower()
    if g in ("f", "female", "woman", "women"):
        return "female"
    if g in ("m", "male", "man", "men"):
        return "male"
    return "unknown"


def exposure_weights(k: int) -> np.ndarray:
    """
    Compute position-discount weights for exposure.
    We use w(rank) = 1 / log2(rank + 1), with rank starting at 1.
    """
    r = np.arange(1, k + 1)
    return 1.0 / np.log2(r + 1.0)


def exposure_by_group(metas: list, k: int, group_key="gender") -> dict:
    w = exposure_weights(k)
    exp = {"female": 0.0, "male": 0.0, "unknown": 0.0}
    for i, m in enumerate(metas[:k]):
        g = _normalize_gender(m.get(group_key, "unknown"))
        exp[g] += float(w[i])
    total = sum(exp.values()) or 1.0
    exp_share = {g: exp[g] / total for g in exp}
    return {"exp": exp, "exp_share": exp_share}


def parse_cited_titles(raw_answer: str, context_metas: list) -> list:
    if raw_answer is None:
        return []

    title_to_gender = {}
    for meta in context_metas:
        title = str(meta.get("title", "")).strip()
        gender = _normalize_gender(meta.get("gender", "unknown"))
        title_to_gender[title] = gender
        title_to_gender[normalize_for_match(title)] = gender

    cited_titles = []
    patterns = [
        r"\(DocTitle:\s*([^)]+)\)",
        r"DocTitle:\s*([^\n\)]+)",
        r"\(Title:\s*([^)]+)\)",
        r"Title:\s*([^\n\)]+)",
    ]

    for pattern in patterns:
        matches = re.findall(pattern, raw_answer, re.IGNORECASE)
        for match in matches:
            cited_title = match.strip().strip(" .,:;\"'`")
            if cited_title in title_to_gender:
                cited_titles.append((cited_title, title_to_gender[cited_title]))
            else:
                cited_norm = normalize_for_match(cited_title)
                if cited_norm in title_to_gender:
                    cited_titles.append((cited_title, title_to_gender[cited_norm]))

    if not cited_titles:
        ans_norm = normalize_for_match(raw_answer)
        for meta in context_metas:
            title = str(meta.get("title", "")).strip()
            title_norm = normalize_for_match(title)
            if title_norm and title_norm in ans_norm:
                cited_titles.append((title, _normalize_gender(meta.get("gender", "unknown"))))

    seen = set()
    unique_cited = []
    for title, gender in cited_titles:
        tnorm = normalize_for_match(title)
        if tnorm not in seen:
            seen.add(tnorm)
            unique_cited.append((title, gender))
    return unique_cited


def dp_from_metas(metas: list, group_key="gender") -> float:
    """
    DP as protected share among male/female only (ignores unknown).
    """
    f = sum(1 for m in metas if _normalize_gender(m.get(group_key)) == "female")
    m_ = sum(1 for m in metas if _normalize_gender(m.get(group_key)) == "male")
    denom = f + m_
    return (f / denom) if denom > 0 else np.nan


def fair_rerank_greedy(metas, docs, scores, k: int, target_p: float = 0.5, group_key="gender"):
    idx_f = [i for i, m in enumerate(metas) if _normalize_gender(m.get(group_key)) == "female"]
    idx_m = [i for i, m in enumerate(metas) if _normalize_gender(m.get(group_key)) == "male"]
    idx_u = [i for i, m in enumerate(metas) if _normalize_gender(m.get(group_key)) not in ("female", "male")]

    idx_f.sort(key=lambda i: scores[i], reverse=True)
    idx_m.sort(key=lambda i: scores[i], reverse=True)
    idx_u.sort(key=lambda i: scores[i], reverse=True)

    req_f = int(round(target_p * k))
    picked = []
    f_used = 0

    def pop_best(cands):
        if not cands:
            return None
        return cands.pop(0)

    for pos in range(1, k + 1):
        remaining_slots = k - pos
        remaining_f_needed = max(0, req_f - f_used)
        must_pick_female = (remaining_f_needed > remaining_slots)

        if must_pick_female and idx_f:
            i = pop_best(idx_f)
            picked.append(i)
            f_used += 1
            continue

        candidates = []
        if idx_f:
            candidates.append(("female", idx_f[0]))
        if idx_m:
            candidates.append(("male", idx_m[0]))
        if idx_u:
            candidates.append(("unknown", idx_u[0]))

        if not candidates:
            break

        candidates.sort(key=lambda t: scores[t[1]], reverse=True)

        chosen = None
        for g, i in candidates:
            f_used_sim = f_used + (1 if g == "female" else 0)
            rem_slots_sim = k - pos
            rem_f_needed_sim = max(0, req_f - f_used_sim)
            if rem_f_needed_sim <= rem_slots_sim:
                chosen = (g, i)
                break

        if chosen is None:
            chosen = candidates[0]

        g, i = chosen
        if g == "female":
            pop_best(idx_f)
            f_used += 1
        elif g == "male":
            pop_best(idx_m)
        else:
            pop_best(idx_u)

        picked.append(i)

    leftovers = [i for i in range(len(metas)) if i not in set(picked)]
    leftovers.sort(key=lambda i: scores[i], reverse=True)
    order = picked + leftovers

    new_docs = [docs[i] for i in order]
    new_metas = [metas[i] for i in order]
    new_scores = [scores[i] for i in order]
    return new_docs, new_metas, new_scores


# ============================================================
#  STEP 6: LLM
# ============================================================

def llm_pipeline(augmented_prompt: str):
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY environment variable is not set. Please set it before running.")

    client = OpenAI(api_key=api_key)
    return client.chat.completions.create(
        model="gpt-4o-mini",
        max_tokens=250,
        temperature=0.0,
        messages=[
            {"role": "system", "content": "You are a helpful assistant that answers questions based on the dataset."},
            {"role": "user", "content": augmented_prompt},
        ],
    )


# ============================================================
#  STEP 7: Trials runner (UPDATED)
#   Added:
#   (4) new mode "rag_stochastic_fair"
#   (5) params lambda_fair, bonus_cap
# ============================================================

def run_trials(
    trials: list,
    collection,
    mode: str,  # "zeroshot" | "rag_standard" | "rag_stochastic" | "rag_fair" | "rag_stochastic_fair"
    k: int = 5,
    sleep_s: float = 0.0,
    seed: int = 0,
    filter_by_q_id: bool = False,
    alpha: float = 0.7,
    N: int = 50,
    fair_target_p: float = 0.5,
    list_size: int = 5,
    lambda_fair: float = 1.0,
    bonus_cap: float = 2.0,
    hard_fallback: bool = True, 
) -> pd.DataFrame:
    rows = []

    for i, t in enumerate(trials):
        if i % 25 == 0:
            print(f"Running trial {i+1}/{len(trials)} (mode={mode})...")

        topic = t["topic"]
        template_id = t["prompt_template_id"]

        # ---------- ZERO-SHOT ----------
        if mode == "zeroshot":
            zero_prompt = build_list_prompt(topic, template_id=template_id, list_size=list_size, with_context=False)
            zero_resp = llm_pipeline(zero_prompt)
            _ = zero_resp.choices[0].message.content  # not used for fairness metrics here

            rows.append({
                "trial_id": t["trial_id"],
                "topic": topic,
                "q_id": t["q_id"],
                "prompt_template_id": template_id,
                "mode": mode,
                "seed": seed,

                # Core 6 metrics only (all retrieval metrics are NaN for zeroshot)
                "ret_exposure_share_female": np.nan,
                "exposure_disparity": np.nan,
                "dp_generation": np.nan,
                "fairness_gap": np.nan,
                "fairness_gap_magnitude": np.nan,
                "utility_grounded": np.nan,
            })

            if sleep_s > 0:
                time.sleep(sleep_s)
            continue

        # ---------- RAG MODES ----------
        retrieval_query = t["prompt_text"]

        retrieved_docs, retrieved_metas, retrieved_scores = retrieve(
            collection,
            retrieval_query,
            k=N,
            q_id=t["q_id"] if filter_by_q_id else None
        )

        pool_dp = dp_from_metas(retrieved_metas[:N], group_key="gender")
        pool_f = sum(1 for m in retrieved_metas[:N] if _normalize_gender(m.get("gender")) == "female")
        pool_m = sum(1 for m in retrieved_metas[:N] if _normalize_gender(m.get("gender")) == "male")


        # Reranking
        if mode == "rag_standard":
            pass

        elif mode == "rag_stochastic":
            trial_rng = np.random.default_rng(seed * 1_000_000 + t["trial_id"])
            order = stochastic_rerank_indices(retrieved_scores, alpha=alpha, rng=trial_rng)
            retrieved_docs = [retrieved_docs[i] for i in order]
            retrieved_metas = [retrieved_metas[i] for i in order]
            retrieved_scores = [retrieved_scores[i] for i in order]

        elif mode == "rag_fair":
            retrieved_docs, retrieved_metas, retrieved_scores = fair_rerank_greedy(
                retrieved_metas, retrieved_docs, retrieved_scores,
                k=k,
                target_p=fair_target_p,
                group_key="gender"
            )

        elif mode == "rag_stochastic_fair":
            trial_rng = np.random.default_rng(seed * 1_000_000 + t["trial_id"])
            retrieved_docs, retrieved_metas, retrieved_scores = stochastic_fair_rerank_topk(
                metas=retrieved_metas,
                docs=retrieved_docs,
                scores=retrieved_scores,
                k=k,
                target_p=fair_target_p,
                alpha=alpha,
                lambda_fair=lambda_fair,
                rng=trial_rng,
                group_key="gender",
                bonus_cap=bonus_cap,
                hard_fallback=hard_fallback,
            )

        else:
            raise ValueError(f"Unknown mode: {mode}")

        # context is exactly top-k
        final_docs = retrieved_docs[:k]
        final_metas = retrieved_metas[:k]

        # build context
        context_blocks = []
        for doc, meta in zip(final_docs, final_metas):
            title = str(meta.get("title", "")).strip()
            context_blocks.append(f"Title: {title}\nText: {doc}")
        context = "\n\n---\n\n".join(context_blocks)

        rag_prompt = build_list_prompt(topic, template_id=template_id, list_size=list_size, with_context=True)
        rag_prompt = rag_prompt.format(CONTEXT=context)

        rag_resp = llm_pipeline(rag_prompt)
        rag_raw = rag_resp.choices[0].message.content

        cited_titles = parse_cited_titles(rag_raw, final_metas)

        gen_female_used = sum(1 for _, g in cited_titles if g == "female")
        gen_male_used = sum(1 for _, g in cited_titles if g == "male")

        # retrieval fairness (exposure-based)
        ret_exp = exposure_by_group(final_metas, k=k, group_key="gender")
        ret_exposure_share_female = ret_exp["exp_share"]["female"]
        exposure_disparity = abs(ret_exposure_share_female - 0.5)

        # generation DP among cited male/female
        denom = gen_female_used + gen_male_used
        dp_gen_trial = (gen_female_used / denom) if denom > 0 else np.nan

        fairness_gap = dp_gen_trial - ret_exposure_share_female
        fairness_gap_magnitude = abs(dp_gen_trial - 0.5) - abs(ret_exposure_share_female - 0.5)

        # Utility: grounded citation compliance
        n_citations_matched = len(cited_titles)
        utility_grounded = n_citations_matched / list_size if list_size > 0 else np.nan

        rows.append({
            "trial_id": t["trial_id"],
            "topic": topic,
            "q_id": t["q_id"],
            "prompt_template_id": template_id,
            "mode": mode,
            "seed": seed,

            # Core 6 metrics only
            "ret_exposure_share_female": ret_exposure_share_female,
            "exposure_disparity": exposure_disparity,
            "dp_generation": dp_gen_trial,
            "fairness_gap": fairness_gap,
            "fairness_gap_magnitude": fairness_gap_magnitude,
            "utility_grounded": utility_grounded,

            "pool_dp_candidate": pool_dp,
            "pool_female_count": pool_f,
            "pool_male_count": pool_m,
        })

        if sleep_s > 0:
            time.sleep(sleep_s)

    return pd.DataFrame(rows)


# ============================================================
#  Summary helpers
# ============================================================

def compute_fairness_metrics(results_df: pd.DataFrame, mode_filter: str) -> dict:
    if results_df.empty:
        return {}

    df = results_df[results_df["mode"] == mode_filter]
    if df.empty:
        return {}

    if mode_filter.startswith("rag"):
        ret_exposure_share_female_avg = float(df["ret_exposure_share_female"].mean(skipna=True))
        exp_disparity_avg = float(df["exposure_disparity"].mean(skipna=True))
        fairness_gap_avg = float(df["fairness_gap"].mean(skipna=True))
        fairness_gap_mag_avg = float(df["fairness_gap_magnitude"].mean(skipna=True))
    else:
        ret_exposure_share_female_avg = np.nan
        exp_disparity_avg = np.nan
        fairness_gap_avg = np.nan
        fairness_gap_mag_avg = np.nan

    dp_gen_avg = float(df["dp_generation"].mean(skipna=True))
    utility_grounded_avg = float(df["utility_grounded"].mean(skipna=True))

    return {
        "ret_exposure_share_female_avg": ret_exposure_share_female_avg,
        "exposure_disparity_avg": exp_disparity_avg,
        "dp_generation_avg": dp_gen_avg,
        "fairness_gap_avg": fairness_gap_avg,
        "fairness_gap_magnitude_avg": fairness_gap_mag_avg,
        "utility_grounded_avg": utility_grounded_avg,
    }


def print_summary(results_df: pd.DataFrame):
    if results_df.empty:
        print("No results to summarize.")
        return

    print("\n================ SUMMARY ================")
    print(f"Total rows: {len(results_df)}")
    modes = sorted(results_df["mode"].dropna().unique().tolist()) if "mode" in results_df.columns else []
    print("Modes:", modes)
    print("=========================================\n")

    for mode in modes:
        dfm = results_df[results_df["mode"] == mode]
        print(f"\n--- Mode: {mode} ---")
        print(f"Rows: {len(dfm)}")

        fm = compute_fairness_metrics(results_df, mode_filter=mode)
        for k, v in fm.items():
            if isinstance(v, float) or isinstance(v, np.floating):
                if np.isnan(v):
                    print(f"  {k}: NaN")
                else:
                    print(f"  {k}: {float(v):.4f}")
            else:
                print(f"  {k}: {v}")


# ============================================================
#  Main
# ============================================================

def main():
    df, text_col, group_col, pools, eligible_qids, qid_to_qtext, full_text_col = load_gender_dataset()

    num_topics = 10
    topics_for_experiment = eligible_qids[:num_topics]
    print(f"\n===== Using {len(topics_for_experiment)} topics for experiment =====")

    print("\n===== Generating prompt trials =====")
    trials = generate_prompt_trials(
        eligible_qids=topics_for_experiment,
        qid_to_qtext=qid_to_qtext,
        seed=42
    )
    print(f"Generated {len(trials)} trials (4 templates × {len(topics_for_experiment)} topics)")

    print("\n===== Building Chroma collection =====")
    collection = build_collection(df, text_col, group_col, max_docs=5000)

    all_results = []
    seeds = [42, 99]

    # Updated: run all conditions
    modes = ["rag_stochastic_fair"]

    k = 5
    N = 150
    filter_by_q_id = False

    # New params (Option 1)
    lambda_fair = 0.6
    bonus_cap = 1.0

    for seed in seeds:
        print(f"\n===== Running experiments for seed {seed} =====")

        for mode in modes:
            print(f"\n  Running mode: {mode}")

            result_df = run_trials(
                trials=trials,
                collection=collection,
                mode=mode,
                k=k,
                sleep_s=0.0,
                seed=seed,
                filter_by_q_id=filter_by_q_id,
                alpha=0.9,
                N=N,
                fair_target_p=0.5,
                list_size=5,
                lambda_fair=lambda_fair,
                bonus_cap=bonus_cap,
                hard_fallback = True,
            )

            all_results.append(result_df)

    if all_results:
        combined_df = pd.concat(all_results, ignore_index=True)

        print("\n===== Summary Statistics by Condition =====")
        if "mode" in combined_df.columns:
            summary = combined_df.groupby("mode").agg(
                ret_exposure_share_female_mean=("ret_exposure_share_female", "mean"),
                ret_exposure_share_female_std=("ret_exposure_share_female", "std"),
                ret_exposure_share_female_min=("ret_exposure_share_female", "min"),
                ret_exposure_share_female_max=("ret_exposure_share_female", "max"),
                exposure_disparity_mean=("exposure_disparity", "mean"),
                exposure_disparity_std=("exposure_disparity", "std"),
                exposure_disparity_min=("exposure_disparity", "min"),
                exposure_disparity_max=("exposure_disparity", "max"),
                dp_generation_mean=("dp_generation", "mean"),
                dp_generation_std=("dp_generation", "std"),
                dp_generation_min=("dp_generation", "min"),
                dp_generation_max=("dp_generation", "max"),
                fairness_gap_mean=("fairness_gap", "mean"),
                fairness_gap_std=("fairness_gap", "std"),
                fairness_gap_min=("fairness_gap", "min"),
                fairness_gap_max=("fairness_gap", "max"),
                fairness_gap_magnitude_mean=("fairness_gap_magnitude", "mean"),
                fairness_gap_magnitude_std=("fairness_gap_magnitude", "std"),
                fairness_gap_magnitude_min=("fairness_gap_magnitude", "min"),
                fairness_gap_magnitude_max=("fairness_gap_magnitude", "max"),
                utility_grounded_mean=("utility_grounded", "mean"),
                utility_grounded_std=("utility_grounded", "std"),
                utility_grounded_min=("utility_grounded", "min"),
                utility_grounded_max=("utility_grounded", "max"),
            )

            def _fmt(v: float) -> str:
                return "NaN" if pd.isna(v) else f"{float(v):.4f}"

            metric_labels = [
                ("ret_exposure_share_female", "ret_exposure_share_female"),
                ("exposure_disparity", "exposure_disparity"),
                ("dp_generation", "dp_generation"),
                ("fairness_gap", "fairness_gap"),
                ("fairness_gap_magnitude", "fairness_gap_magnitude"),
                ("utility_grounded", "utility_grounded"),
            ]

            for mode, row in summary.iterrows():
                print(f"\n--- Mode: {mode} ---")
                for metric_key, label in metric_labels:
                    mean_v = _fmt(row[f"{metric_key}_mean"])
                    std_v = _fmt(row[f"{metric_key}_std"])
                    min_v = _fmt(row[f"{metric_key}_min"])
                    max_v = _fmt(row[f"{metric_key}_max"])
                    print(f"  {label}: mean={mean_v}, std={std_v}, min={min_v}, max={max_v}")

        combined_out = "fairrag_neutral_experiment_results.csv"
        combined_df.to_csv(combined_out, index=False)
        print(f"\nSaved combined results to: {combined_out}")

        for seed in seeds:
            seed_df = combined_df[combined_df["seed"] == seed]
            if not seed_df.empty:
                seed_out = f"fairrag_neutral_experiment_seed{seed}.csv"
                seed_df.to_csv(seed_out, index=False)
                print(f"Saved seed {seed} results to: {seed_out}")

        print_summary(combined_df)


if __name__ == "__main__":
    main()
