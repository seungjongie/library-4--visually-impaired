# -*- coding: utf-8 -*-
"""국립중앙도서관 서지정보 유통지원시스템(SEOJI) API로 책 제목 -> ISBN/서지정보를
조회한다 (https://www.nl.go.kr/seoji/SearchApi.do).

인증키(VOICE_RAG_NL_CERT_KEY)가 아직 없거나 조회에 실패해도 예외를 던지지
않는다 - ISBN은 있으면 좋은 부가 정보고, 없어도 book_key.py의 제목 해시 +
rag_query.py의 도서명 매칭만으로 서비스는 계속 동작해야 한다.
"""
import os

import requests
from loguru import logger

NL_SEOJI_URL = "https://www.nl.go.kr/seoji/SearchApi.do"
CERT_KEY = os.environ.get("VOICE_RAG_NL_CERT_KEY", "")


def lookup_isbn_by_title(title: str, timeout: int = 8) -> dict | None:
    """title로 국립중앙도서관 서지정보를 검색해 첫 결과를 반환한다.

    반환: {"isbn": str, "title": str, "author": str, "publisher": str} 또는
    (키 미설정/조회 실패/결과 없음 시) None.
    """
    if not CERT_KEY:
        logger.debug("[book_lookup] VOICE_RAG_NL_CERT_KEY 미설정, ISBN 조회 건너뜀")
        return None
    if not title:
        return None

    try:
        resp = requests.get(
            NL_SEOJI_URL,
            params={
                "cert_key": CERT_KEY,
                "result_style": "json",
                "page_no": 1,
                "page_size": 1,
                "title_info": title,
            },
            timeout=timeout,
        )
        resp.raise_for_status()
        data = resp.json()
    except Exception as e:
        logger.warning(f"[book_lookup] 국립중앙도서관 API 호출 실패, 건너뜀: {e}")
        return None

    if data.get("RESULT") == "ERROR":
        logger.warning(f"[book_lookup] API 에러: {data.get('ERR_MESSAGE')}")
        return None

    docs = data.get("docs") or []
    if not docs:
        logger.debug(f"[book_lookup] '{title}' 서지정보 없음")
        return None

    doc = docs[0]
    return {
        "isbn": doc.get("EA_ISBN") or doc.get("SET_ISBN"),
        "title": doc.get("TITLE"),
        "author": doc.get("AUTHOR"),
        "publisher": doc.get("PUBLISHER"),
    }


if __name__ == "__main__":
    import json

    print(json.dumps(lookup_isbn_by_title("소년이 온다"), ensure_ascii=False, indent=2))
