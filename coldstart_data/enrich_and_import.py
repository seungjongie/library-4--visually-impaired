# -*- coding: utf-8 -*-
"""2단계: LLM으로 sentiment_tags를 보강하고 ChromaDB(book_reviews_coldstart)에 적재한다.

원본 리뷰 문장 자체는 절대 다시 쓰지 않는다 - 실제 독자가 쓴 문장이라는 진정성이
중요하고, LLM 재작성은 원문 왜곡/환각 위험이 있기 때문이다. 대신 LLM은 각 리뷰에
sentiment_tags(감정/주제 키워드 2~4개)만 새로 붙인다. 이 필드는 rag/rag_query.py의
search_similar_reviews()가 이미 반환 스키마에 포함해뒀던 것(원래는 콜드스타트
파이프라인에서 채워질 예정이었으나 비어있던 값)이라, RAG 컨텍스트가 더 구체적인
후속 질문을 만드는 데 바로 쓰인다.

임베딩은 rag/rag_query.py의 embed()와 동일하게 Ollama bge-m3로 - 실사용 검색과
같은 모델이어야 코사인 유사도가 의미 있다.

중간에 죽어도 이어서 돌릴 수 있게 CHECKPOINT_EVERY행마다 진행 상황을 저장한다.
"""
import csv
import json
import os
import sys
import time

import chromadb
import requests

SRC = "dongseo_book_review_clean.csv"
PROGRESS_PATH = "enrich_progress.json"
CHECKPOINT_EVERY = 20

OLLAMA_CHAT_URL = "http://localhost:11434/api/chat"
OLLAMA_EMBED_URL = "http://localhost:11434/v1/embeddings"
TAG_MODEL = "qwen2.5:7b"
EMBED_MODEL = "bge-m3"

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHROMA_DIR = os.environ.get("VOICE_RAG_CHROMA_DIR", os.path.join(_PROJECT_ROOT, "chroma_db"))
COLLECTION_NAME = os.environ.get("VOICE_RAG_CHROMA_COLLECTION", "book_reviews_coldstart")

TAG_PROMPT = """다음은 어떤 책에 대한 독자 리뷰야. 이 리뷰의 감정/주제를 짧은 한국어
키워드 2~4개로 뽑아줘. 쉼표로만 구분하고 다른 말은 절대 붙이지 마.
예: 감동적,힐링,위로

리뷰: {review}

키워드:"""


def get_tags(review: str) -> str:
    resp = requests.post(
        OLLAMA_CHAT_URL,
        json={
            "model": TAG_MODEL,
            "messages": [{"role": "user", "content": TAG_PROMPT.format(review=review)}],
            "stream": False,
            "options": {"temperature": 0.3, "num_predict": 40},
        },
        timeout=60,
    )
    resp.raise_for_status()
    raw = resp.json()["message"]["content"].strip()
    # 모델이 줄바꿈/따옴표/불필요한 설명을 붙이는 경우가 있어 첫 줄만, 쉼표 구분
    # 토큰만 남기고 나머지는 버린다.
    first_line = raw.splitlines()[0]
    tags = [t.strip() for t in first_line.split(",") if t.strip()]
    return ",".join(tags[:4])


def embed(text: str) -> list:
    resp = requests.post(OLLAMA_EMBED_URL, json={"model": EMBED_MODEL, "input": text}, timeout=30)
    resp.raise_for_status()
    return resp.json()["data"][0]["embedding"]


def load_progress() -> int:
    if os.path.exists(PROGRESS_PATH):
        with open(PROGRESS_PATH, encoding="utf-8") as f:
            return json.load(f)["done"]
    return 0


def save_progress(done: int):
    with open(PROGRESS_PATH, "w", encoding="utf-8") as f:
        json.dump({"done": done}, f)


def main():
    with open(SRC, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    client = chromadb.PersistentClient(path=CHROMA_DIR)
    collection = client.get_or_create_collection(COLLECTION_NAME, metadata={"hnsw:space": "cosine"})

    start = load_progress()
    total = len(rows)
    print(f"[enrich_and_import] 전체 {total}건, {start}번째부터 재개", flush=True)

    batch_ids, batch_embs, batch_docs, batch_metas = [], [], [], []

    for i in range(start, total):
        r = rows[i]
        review = r["내용"]
        try:
            tags = get_tags(review)
        except Exception as e:
            print(f"[{i}] 태깅 실패, 태그 없이 진행: {e}", flush=True)
            tags = ""
        try:
            vec = embed(review)
        except Exception as e:
            print(f"[{i}] 임베딩 실패, 건너뜀: {e}", flush=True)
            continue

        doc_id = f"coldstart-{i}"
        batch_ids.append(doc_id)
        batch_embs.append(vec)
        batch_docs.append(review)
        batch_metas.append(
            {
                "도서명": r["도서명"],
                "저자": r["저자"],
                "작성년월": r["작성년월"],
                "sentiment_tags": tags,
                "source_detail": "콜드스타트",
            }
        )

        if len(batch_ids) >= CHECKPOINT_EVERY or i == total - 1:
            collection.upsert(
                ids=batch_ids, embeddings=batch_embs, documents=batch_docs, metadatas=batch_metas
            )
            save_progress(i + 1)
            print(f"[enrich_and_import] {i + 1}/{total} 적재 완료 (최근 태그 예시: {tags!r})", flush=True)
            batch_ids, batch_embs, batch_docs, batch_metas = [], [], [], []

    print("[enrich_and_import] 전체 완료", flush=True)


if __name__ == "__main__":
    main()
