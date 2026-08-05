# -*- coding: utf-8 -*-
"""음성으로 답한 책 제목으로부터 책 스코핑 키를 만든다.

dongseo_book_review_pipeline/01_preprocess.py의 make_book_temp_id()는
도서명+저자를 정규화해 해시하지만, 여기서는 저자명까지 음성으로 안정적으로
받아내기 어려워(추가 질문/파싱 필요) 제목만으로 해시한다. 따라서 이 키는
전처리 파이프라인의 book_temp_id와 100% 호환되지 않는다 - RAG 스코핑은
rag_query.search_similar_reviews()에서 이 키가 아니라 ChromaDB의 "도서명"
메타데이터 필드로 직접 매칭한다 (아래 normalize_title 참고). 이 키는 주로
review_store에 감상문을 묶어 저장하는 용도로 쓰인다.
"""
import hashlib
import re


def normalize_title(title: str) -> str:
    return re.sub(r"\s+", "", title or "").lower()


def book_key_from_title(title: str) -> str:
    normalized = normalize_title(title)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]
