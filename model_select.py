# -*- coding: utf-8 -*-
"""GPU 서버에 실제로 pull되어 있는 Ollama 모델 중 가장 좋은 것을 골라준다.

CPU 랩탑에서는 EXAONE 4.0 1.2b 고정이었지만, GPU 서버로 옮기며 더 큰 모델을
쓰는 게 목표다. 다만 큰 모델(exaone4.0:32b) pull이 백그라운드에서 아직 끝나지
않았을 수도 있으므로, 매 봇 세션 시작 시점에 실제로 사용 가능한 모델을 확인해서
우선순위대로 고른다 (pull이 끝나면 재시작 없이 다음 세션부터 자동으로 상위
모델을 쓰게 됨).
"""
import ollama
from loguru import logger

# 우선순위: 실측 안정성/속도 기준으로 정렬.
#
# "exaone3.5-32b-voice"가 1순위: 공식 exaone3.5:32b 태그를 기반으로 num_ctx=4096,
# repeat_penalty=1.2로만 조정한 커스텀 태그. 실측 결과 0.6~2초, 매번 깔끔한
# 단일 답변(반복/메타발언/이상한 태그 없음).
#
# "exaone4.0-32b-voice"(ingu627 커뮤니티 배포판 기반)는 2순위로 내림: 실제
# 대화에서 <thought>/</thought> 추론 블록이 불안정하게 새거나(태그가
# "</thought >"처럼 깨지기도 함), repeat_penalty=1(기본값, 사실상 꺼짐) 탓에
# "답: ... 답: ..."을 수십 번 반복하는 무한루프에 빠진 사례를 실측으로 확인함.
# repeat_penalty=1.2/num_predict 캡으로 완화는 했지만 exaone3.5보다 여전히
# 불안정해서 순위를 내렸다.
#
# (HANDOFF.md 기록: Qwen 계열은 1.5b급에서 한국어가 약해 배제됨)
PREFERRED_MODELS = [
    "exaone3.5-32b-voice:latest",
    "exaone4.0-32b-voice:latest",
    "ingu627/exaone4.0:32b",
    "exaone3.5:32b",
    "ingu627/exaone4.0:1.2b",
]

FALLBACK_MODEL = "ingu627/exaone4.0:1.2b"


def pick_llm_model() -> str:
    try:
        available = {m.model for m in ollama.list().models}
    except Exception as e:
        logger.warning(f"[model_select] ollama.list() 실패, 기본값 사용: {e}")
        return FALLBACK_MODEL

    for name in PREFERRED_MODELS:
        # ollama list는 "exaone3.5:32b" 처럼 태그까지 포함해서 돌려준다.
        if name in available:
            logger.info(f"[model_select] LLM 모델 선택: {name}")
            return name

    logger.warning(
        f"[model_select] 선호 모델 중 pull된 게 없음 (available={available}). "
        f"기본값 {FALLBACK_MODEL} 사용."
    )
    return FALLBACK_MODEL
