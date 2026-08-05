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

from . import book_lookup, rag_query

RAG_MIN_MESSAGE_LEN = 6  # 이보다 짧은 대답("네", "응")은 RAG 조회 생략


class InterviewState(TypedDict):
    user_message: str
    turn_count: int
    book_title: str | None
    needs_rag: bool
    rag_results: list


def _classify_node(state: InterviewState) -> InterviewState:
    # 첫 턴(책 제목 답변)은 RAG 없이, 그 이후는 발화 길이로 대략 판단.
    state["needs_rag"] = (
        state["turn_count"] > 0 and len(state["user_message"]) >= RAG_MIN_MESSAGE_LEN
    )
    return state


def _rag_node(state: InterviewState) -> InterviewState:
    state["rag_results"] = rag_query.search_similar_reviews(
        state["user_message"], book_title=state.get("book_title")
    )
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
        # 서비스에서 방금 쌓인 감상문(add_review_to_index)은 저자 정보가 없어
        # 빈 괄호로 나오지 않도록 저자 있을 때만 붙인다.
        author = f"({r['저자']})" if r.get("저자") else ""
        lines.append(f"- 《{r['도서명']}》{author}: {r['text']}")
    return "\n".join(lines)


def _last_user_message(messages: list):
    for msg in reversed(messages):
        if msg.get("role") == "user":
            content = msg.get("content")
            return content if isinstance(content, str) else None
    return None


class RagOrchestrator(FrameProcessor):
    """사용자 턴마다 LangGraph로 RAG 필요 여부를 판단하고 컨텍스트를 보강한다.

    첫 사용자 턴(turn_count == 0)은 봇이 세션 시작 시 물어보는 "오늘 어떤 책
    읽으셨나요?" 질문에 대한 답으로 취급해, RAG 조회 없이 책 제목으로만
    캡처한다 (bot.py의 on_pipeline_started 참고). 이후 턴부터는 이 책 제목으로
    RAG 검색을 스코핑하고, 국립중앙도서관 서지정보 API로 ISBN도 함께 조회해둔다
    (인증키 없으면 book_lookup이 조용히 None을 반환하므로 제목 스코핑만으로
    계속 동작함).
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._turn_count = 0
        self.book_title: str | None = None
        self.book_isbn: str | None = None

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, LLMContextFrame):
            messages = frame.context.get_messages()
            user_message = _last_user_message(messages)

            if user_message and self._turn_count == 0:
                self.book_title = user_message.strip()
                try:
                    info = await asyncio.to_thread(book_lookup.lookup_isbn_by_title, self.book_title)
                    if info and info.get("isbn"):
                        self.book_isbn = info["isbn"]
                        logger.info(f"[RagOrchestrator] 책 확정: {self.book_title} (ISBN {self.book_isbn})")
                    else:
                        logger.info(f"[RagOrchestrator] 책 확정(ISBN 조회 실패/미설정): {self.book_title}")
                except Exception as e:
                    logger.warning(f"[RagOrchestrator] ISBN 조회 중 오류, 제목만 사용: {e}")

            if user_message:
                try:
                    # 그래프 실행(임베딩 요청 + ChromaDB 조회 포함)은 블로킹 I/O라
                    # 이벤트 루프를 막지 않게 스레드로 오프로드한다.
                    state = await asyncio.to_thread(
                        _graph_app.invoke,
                        {
                            "user_message": user_message,
                            "turn_count": self._turn_count,
                            "book_title": self.book_title,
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
