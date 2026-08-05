# -*- coding: utf-8 -*-
"""LangGraph 기반 인터뷰어 오케스트레이터.

사용자 발화가 끝날 때마다(LLMContextFrame) 그래프를 실행해 "이 턴에 RAG 조회가
필요한지" 판단하고, 필요하면 ChromaDB에서 비슷한 기존 리뷰를 찾아 시스템
메시지로 컨텍스트에 주입한 뒤 그대로 통과시킨다.

rag_query.search_similar_reviews()가 이미 데이터 부재를 스스로 흡수하지만,
그래프 실행 자체(예: 임베딩 서버 연결 오류)도 파이프라인을 끊으면 안 되므로
한 겹 더 방어한다 - RAG는 있으면 좋고 없어도 대화는 계속돼야 한다.
"""
import asyncio
from typing import TypedDict

from langgraph.graph import END, StateGraph
from loguru import logger

from pipecat.frames.frames import Frame, LLMContextFrame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

import rag_query

RAG_MIN_MESSAGE_LEN = 6  # 이보다 짧은 대답("네", "응")은 RAG 조회 생략


class InterviewState(TypedDict):
    user_message: str
    turn_count: int
    needs_rag: bool
    rag_results: list


def _classify_node(state: InterviewState) -> InterviewState:
    # 첫 턴(인사/도입)은 RAG 없이, 그 이후는 발화 길이로 대략 판단.
    state["needs_rag"] = (
        state["turn_count"] > 0 and len(state["user_message"]) >= RAG_MIN_MESSAGE_LEN
    )
    return state


def _rag_node(state: InterviewState) -> InterviewState:
    state["rag_results"] = rag_query.search_similar_reviews(state["user_message"])
    return state


def _route(state: InterviewState) -> str:
    return "rag" if state["needs_rag"] else "skip"


def _build_graph():
    graph = StateGraph(InterviewState)
    graph.add_node("classify", _classify_node)
    graph.add_node("rag", _rag_node)
    graph.set_entry_point("classify")
    graph.add_conditional_edges("classify", _route, {"rag": "rag", "skip": END})
    graph.add_edge("rag", END)
    return graph.compile()


_graph_app = _build_graph()


def _format_rag_context(results: list) -> str:
    lines = ["다른 독자들이 비슷한 내용에 대해 남긴 감상 (참고용, 답변은 자연스럽게만 비칠 것):"]
    for r in results:
        lines.append(f"- 《{r['도서명']}》({r['저자']}): {r['text']}")
    return "\n".join(lines)


def _last_user_message(messages: list):
    for msg in reversed(messages):
        if msg.get("role") == "user":
            content = msg.get("content")
            return content if isinstance(content, str) else None
    return None


class RagOrchestrator(FrameProcessor):
    """사용자 턴마다 LangGraph로 RAG 필요 여부를 판단하고 컨텍스트를 보강한다."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._turn_count = 0

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, LLMContextFrame):
            messages = frame.context.get_messages()
            user_message = _last_user_message(messages)

            if user_message:
                try:
                    # 그래프 실행(임베딩 요청 + ChromaDB 조회 포함)은 블로킹 I/O라
                    # 이벤트 루프를 막지 않게 스레드로 오프로드한다.
                    state = await asyncio.to_thread(
                        _graph_app.invoke,
                        {
                            "user_message": user_message,
                            "turn_count": self._turn_count,
                            "needs_rag": False,
                            "rag_results": [],
                        },
                    )
                except Exception as e:
                    logger.warning(f"[RagOrchestrator] RAG 그래프 실행 실패, 건너뜀: {e}")
                    state = {"needs_rag": False, "rag_results": []}

                self._turn_count += 1

                if state["needs_rag"] and state["rag_results"]:
                    logger.info(
                        f"[RagOrchestrator] RAG 조회함 (턴 {self._turn_count}): "
                        f"\"{user_message[:30]}\" -> {len(state['rag_results'])}건"
                    )
                    frame.context.add_message(
                        {"role": "system", "content": _format_rag_context(state["rag_results"])}
                    )
                else:
                    logger.debug(f"[RagOrchestrator] RAG 생략 (턴 {self._turn_count})")

        await self.push_frame(frame, direction)
