# -*- coding: utf-8 -*-
"""LLM 스트리밍 출력을 TTS로 넘기기 전에 정제하는 FrameProcessor.

1) <think>...</think> 추론 블록 제거 (voice_smoketest/think_filter.py 로직 기반).
   LLMFullResponseStartFrame으로 헤 경계를 리셋하므로, 매 응답마다 새로 판단한다.
2) 마크다운/이모지 잔여 표기 제거. 1차 방어선은 시스템 프롬프트("마크다운/이모지
   쓰지 마라")이고, 이 필터는 지시를 어겼을 때를 위한 안전 망이다.

주의: 마크다운 정제는 문장 단위로 모은 다음 한 번에 돌린다. LLM이 토큰을 아주
작은 조각으로 스트리밍하는데, "**볼드**"처럼 여는/닫는 기호가 서로 다른 조각에
걸치면 정규식이 못 잡고 그대로 샌다(실제로 발생 확인: "**정확한 이름 확인:**"이
안 지워지고 그대로 TTS까지 감). 문장 경계(.!?와 줄바꿈) 안에서 모은 후 정제하면
여닫는 기호가 같은 버퍼 안에 들어와서 안전하게 잡힌다.
"""
import re

from loguru import logger

from pipecat.frames.frames import (
    Frame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TextFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

# 모델마다 추론 블록을 닫는 태그가 다르다: exaone4.0:1.2b는 "</think>"만
# (여는 태그 없이) 내보내는 반면, exaone4.0-32b-voice는 Modelfile TEMPLATE이
# 매 답변 앞에 리터럴 "<thought>"를 강제로 삽입해서 "</thought>"로 닫는다.
# 실제 세션에서 32B 모델 답변에 사고 과정 원문("사용자가 ~라고 말하고 있어")이
# 그대로 TTS까지 새는 걸 확인 - "</think>"만 찾던 게 원인이었음.
CLOSE_THINK_TAGS = ["</think>", "</thought>"]

# 문장을 다 모았다 이 경계에서 자른다. 마침표/물음표/느낌표(뒤에 공백 또는
# 문자열 끝) 또는 줄바꿈.
_SENTENCE_BOUNDARY = re.compile(r"[.!?](?=\s|$)|\n+")

# (패턴, 치환값) 쌍. 볼드/이탤릭/코드는 안쪽 텍스트는 남기고 기호만 제거한다.
_MARKDOWN_RULES = [
    (re.compile(r"^#{1,6}\s*", re.MULTILINE), ""),        # 헤더
    (re.compile(r"\*\*(.+?)\*\*"), r"\1"),                 # 볼드
    (re.compile(r"\*(.+?)\*"), r"\1"),                     # 이탤릭
    (re.compile(r"`{1,3}([^`]*)`{1,3}"), r"\1"),           # 코드/인라인코드
    (re.compile(r"^[\-\*•]\s+", re.MULTILINE), ""),        # 리스트 기호(-, *, •)
    (re.compile(r"^\d+[.)]\s*", re.MULTILINE), ""),        # 번호 목록(1. / 2))
    (re.compile(r"^>\s*", re.MULTILINE), ""),              # 인용
    (re.compile(r"^[-*_]{2,}\s*", re.MULTILINE), ""),      # 구분선(---, ***, ___), 뒤에 공백 없이 바로
                                                            # 이어붙는 경우("---하지만")까지 포함
    (re.compile(r"^\[[^\]]{2,40}\]\s*", re.MULTILINE), ""),  # 실제 유출된 "[INSTRUCTION] ..." 같은
                                                              # 대괄호 메타 태그. 음성 대화 답변엔
                                                              # 대괄호 태그가 나올 일이 없으므로 안전.
]

_EMOJI_PATTERN = re.compile(
    "[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF]+",
    flags=re.UNICODE,
)


def strip_markdown_and_emoji(text: str) -> str:
    """마크다운 잔여/이모지를 제거한다. 문장 단위로 모은 텍스트에 대해 호출할 것."""
    for pattern, repl in _MARKDOWN_RULES:
        text = pattern.sub(repl, text)
    text = _EMOJI_PATTERN.sub("", text)
    text = re.sub(r"\s{2,}", " ", text)
    return text.strip()


class LLMOutputCleaner(FrameProcessor):
    """<think> 블록을 걸러내고, 문장 단위로 모아 마크다운/이모지를 정제한다."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._think_buffer = ""
        self._answer_started = False
        self._sentence_buffer = ""

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, LLMFullResponseStartFrame):
            self._think_buffer = ""
            self._answer_started = False
            self._sentence_buffer = ""
            await self.push_frame(frame, direction)
        elif isinstance(frame, LLMFullResponseEndFrame):
            leftover = self._flush_if_no_think()
            if leftover:
                await self._feed_sentence_buffer(leftover)
            await self._flush_sentence_buffer()
            await self.push_frame(frame, direction)
        elif isinstance(frame, TextFrame):
            logger.debug(f"[LLMOutputCleaner] raw chunk from LLM: {frame.text!r}")
            visible = self._feed_think_filter(frame.text)
            if visible:
                await self._feed_sentence_buffer(visible)
        else:
            await self.push_frame(frame, direction)

    async def _feed_sentence_buffer(self, chunk: str):
        """문장 경계가 나올 때까지 모으다가, 경계가 보이면 그 구간만 정제해서 내보낸다."""
        self._sentence_buffer += chunk
        while True:
            m = _SENTENCE_BOUNDARY.search(self._sentence_buffer)
            if not m:
                break
            end = m.end()
            sentence, self._sentence_buffer = (
                self._sentence_buffer[:end],
                self._sentence_buffer[end:],
            )
            await self._emit(sentence)

    async def _flush_sentence_buffer(self):
        if self._sentence_buffer:
            await self._emit(self._sentence_buffer)
            self._sentence_buffer = ""

    async def _emit(self, text: str):
        cleaned = strip_markdown_and_emoji(text)
        if cleaned:
            await self.push_frame(LLMTextFrame(text=cleaned))

    def _feed_think_filter(self, chunk: str) -> str:
        """think_filter.ThinkFilter와 동일한 로직: 중복 닫는 태그는 안전하게 처리."""
        if self._answer_started:
            for tag in CLOSE_THINK_TAGS:
                chunk = chunk.replace(tag, "")
            return chunk

        self._think_buffer += chunk
        idx, tag_len = -1, 0
        for tag in CLOSE_THINK_TAGS:
            found = self._think_buffer.rfind(tag)
            if found > idx:
                idx, tag_len = found, len(tag)
        if idx == -1:
            return ""

        visible = self._think_buffer[idx + tag_len:]
        self._answer_started = True
        self._think_buffer = ""
        return visible

    def _flush_if_no_think(self) -> str:
        if self._answer_started:
            return ""
        visible = self._think_buffer
        if visible:
            # 이 턴엔 </think>나 </thought>가 한 번도 안 나왔다는 뜻 - 즉 모델
            # 응답 전체가 마크다운/이모지 제거 말고는 아무 필터도 안 거치고
            # 그대로 TTS로 나간다. 메타 서술("참가자가 ~라고 말했다" 등) 유출
            # 의심 시 이 로그로 원문을 그대로 확인할 것.
            logger.warning(
                f"[LLMOutputCleaner] think-tag 없이 응답 전체가 그대로 통과됨: {visible!r}"
            )
        self._answer_started = True
        self._think_buffer = ""
        return visible
