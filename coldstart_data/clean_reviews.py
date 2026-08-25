# -*- coding: utf-8 -*-
"""1단계: 규칙 기반 정제.

원본 dongseo_book_review_raw.csv(EUC-KR 모지바케를 복원한 원문)에서:
- 앞뒤 공백/중복 공백/개행을 정리하고
- (도서명, 내용) 완전 중복 행을 제거하고
- 내용이 사실상 빈 값(공백만)인 행을 제거한다

인용부호("...")는 리뷰어가 책 속 문장을 직접 인용한 것이라 그대로 둔다
(실제로 확인함 - 모지바케 잔여물이 아니라 정상적인 인용 표기).
"""
import csv
import re

SRC = "dongseo_book_review_raw.csv"
DST = "dongseo_book_review_clean.csv"

_WHITESPACE = re.compile(r"\s+")


def clean_text(t: str) -> str:
    return _WHITESPACE.sub(" ", t).strip()


def main():
    with open(SRC, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    seen = set()
    cleaned = []
    for r in rows:
        content = clean_text(r["내용"])
        if not content:
            continue
        key = (r["도서명"], content)
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(
            {
                "구분": r["구분"],
                "작성년월": r["작성년월"],
                "도서명": clean_text(r["도서명"]),
                "저자": clean_text(r["저자"]),
                "출판사": clean_text(r["출판사"]),
                "도서가격": r["도서가격"],
                "내용": content,
            }
        )

    with open(DST, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(cleaned[0].keys()))
        writer.writeheader()
        writer.writerows(cleaned)

    print(f"원본 {len(rows)}건 -> 정제 후 {len(cleaned)}건 ({DST}에 저장)")


if __name__ == "__main__":
    main()
