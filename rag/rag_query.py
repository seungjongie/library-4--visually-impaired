# -*- coding: utf-8 -*-
"""ChromaDB(book_reviews_coldstart)에서 사용자 발화와 의미적으로 유사한 기존
독서 리뷰를 검색하는 래퍼.

Desktop/dongseo_book_review_pipeline/04_validate_search.py의 embed() + query()
패턴을 그대로 재사용한다. GPU 서버로 옮기며 CHROMA_DIR을 환경변수
(VOICE_RAG_CHROMA_DIR)로 뺐다 - 원래 Windows 절대경로였던 걸 서버마다
다시 고쳐 쓰지 않게 하기 위함. 아직 실제 chroma_db 데이터(원본 1,476건)가
이 서버로 옮겨오지 않은 상태라, 컬렉션이 없거나 비어 있어도 예외를 던지지
않고 빈 리스트를 반환한다 (RagOrchestrator가 그대로 통과시키도록).
"""
import os

import requests
import chromadb
from loguru import logger

OLLAMA_EMBEDDINGS_URL = os.environ.get(
    "VOICE_RAG_OLLAMA_EMBEDDINGS_URL", "http://localhost:11434/v1/embeddings"
)
EMBEDDING_MODEL = os.environ.get("VOICE_RAG_EMBEDDING_MODEL", "bge-m3")
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHROMA_DIR = os.environ.get(
    "VOICE_RAG_CHROMA_DIR",
    os.path.join(_PROJECT_ROOT, "chroma_db"),
)
CHROMA_COLLECTION_NAME = os.environ.get(
    "VOICE_RAG_CHROMA_COLLECTION", "book_reviews_coldstart"
)

_collection = None
_collection_unavailable = False


def _get_collection():
    """컬렉션이 없으면(데이터 미이관 등) 매번 재시도하지 않도록 한 번만 경고하고
    None을 캐싱한다."""
    global _collection, _collection_unavailable
    if _collection is not None:
        return _collection
    if _collection_unavailable:
        return None
    try:
        client = chromadb.PersistentClient(path=CHROMA_DIR)
        _collection = client.get_collection(CHROMA_COLLECTION_NAME)
        return _collection
    except Exception as e:
        _collection_unavailable = True
        logger.warning(
            f"[rag_query] ChromaDB 컬렉션 '{CHROMA_COLLECTION_NAME}'을 "
            f"'{CHROMA_DIR}'에서 찾을 수 없음 ({e}). RAG 없이 계속 진행함. "
            f"dongseo_book_review_pipeline의 chroma_db/ 데이터를 이 경로로 "
            f"옮기면 자동으로 활성화됨."
        )
        return None


def embed(text: str) -> list:
    resp = requests.post(
        OLLAMA_EMBEDDINGS_URL,
        json={"model": EMBEDDING_MODEL, "input": text},
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()["data"][0]["embedding"]


def search_similar_reviews(query_text: str, n_results: int = 3, book_title: str | None = None) -> list:
    """query_text와 의미적으로 유사한 기존 독서 리뷰 n_results건을 반환한다.
    데이터가 아직 없으면(컬렉션 부재) 빈 리스트를 반환한다.

    book_title이 주어지면 먼저 해당 도서명과 정확히 일치하는 리뷰로만 검색을
    좁혀본다 (진짜 ISBN 대신 도서명 exact-match로 스코핑 - 음성으로 받은 제목이라
    ChromaDB 메타데이터의 "도서명"과 토씨까지 같아야 걸린다). 그 필터로 결과가
    하나도 없으면 - 실제로 다른 도서인지, STT/발화 표현이 살짝 달라 매칭만
    실패한 건지 구분할 수 없으므로 - 필터 없이 전체 컬렉션에서 한 번 더
    검색해 최소한 의미적으로 관련 있는 리뷰는 참고할 수 있게 한다.

    반환 항목: {"도서명", "저자", "text", "sentiment_tags", "distance"}
    """
    collection = _get_collection()
    if collection is None:
        return []

    try:
        vec = embed(query_text)
        where = {"도서명": book_title} if book_title else None
        res = collection.query(query_embeddings=[vec], n_results=n_results, where=where)
        if book_title and not res["ids"][0]:
            logger.debug(f"[rag_query] 도서명 '{book_title}' 일치 리뷰 없음, 필터 없이 재검색")
            res = collection.query(query_embeddings=[vec], n_results=n_results)
    except Exception as e:
        logger.warning(f"[rag_query] 검색 실패, RAG 없이 계속 진행함: {e}")
        return []

    results = []
    for doc, meta, dist in zip(
        res["documents"][0], res["metadatas"][0], res["distances"][0]
    ):
        results.append(
            {
                "도서명": meta.get("도서명"),
                "저자": meta.get("저자"),
                "text": doc,
                "sentiment_tags": meta.get("sentiment_tags"),
                "distance": dist,
            }
        )
    return results


if __name__ == "__main__":
    import json

    for r in search_similar_reviews("이 책 정말 감동적이었어요"):
        print(json.dumps(r, ensure_ascii=False, indent=2))
