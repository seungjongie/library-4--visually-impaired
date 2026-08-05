# -*- coding: utf-8 -*-
"""세션이 끝난 대화 기록을 참가자 1인칭 감상문으로 요약한다.

파이프라인 안(스트리밍 대화용 OLLamaLLMService)이 아니라 세션 종료 시점에
한 번만 호출되는 독립적인 요청이라, pipecat 프레임을 거치지 않고 Ollama
네이티브 API를 직접 호출한다.
"""
import requests
from loguru import logger

OLLAMA_CHAT_URL = "http://localhost:11434/api/chat"

SUMMARY_SYSTEM_PROMPT = (
    "다음은 독후 인터뷰 대화 기록이다. 참가자(user)의 발언만을 근거로, "
    "참가자가 직접 쓴 것처럼 1인칭 감상문을 3~5문장으로 요약하라. "
    "인터뷰어(assistant)의 질문 내용은 요약에 포함하지 말고, 참가자의 감상과 "
    "생각만 담아라. 마크다운이나 목록 기호 없이 자연스러운 문장으로만 작성하라."
)


def summarize_review(model: str, messages: list, timeout: int = 60) -> str | None:
    """대화 메시지 목록(role/content dict)을 참가자 1인칭 감상문으로 요약한다.
    대화 내용이 없거나 요약 실패 시 None을 반환한다."""
    convo = "\n".join(
        f"{'참가자' if m.get('role') == 'user' else '인터뷰어'}: {m.get('content')}"
        for m in messages
        if m.get("role") in ("user", "assistant") and isinstance(m.get("content"), str)
    )
    if not convo.strip():
        return None

    try:
        resp = requests.post(
            OLLAMA_CHAT_URL,
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": SUMMARY_SYSTEM_PROMPT},
                    {"role": "user", "content": convo},
                ],
                "stream": False,
                "keep_alive": -1,
            },
            timeout=timeout,
        )
        resp.raise_for_status()
        return resp.json()["message"]["content"].strip()
    except Exception as e:
        logger.warning(f"[review_summarizer] 감상문 요약 실패: {e}")
        return None
