# -*- coding: utf-8 -*-
"""WebRTC 백엔드 - pipecat-ai 개발용 런너로 FastAPI+WebRTC 시그널링을 전부
맡기고, bot(runner_args) 진입점만 정의한다.

GPU 서버 이관판: CPU 랩탑에서는 모델 크기를 작게(Whisper small, EXAONE 1.2b)
눌러야 했지만, 이 서버는 RTX 4090 x4라 그럴 필요가 없다. STT/LLM을 최대
품질로 올리고, LLM은 model_select.pick_llm_model()로 실제 pull된 모델 중
가장 큰 것을 세션 시작 시점에 자동 선택한다 (백그라운드 pull이 아직 안
끝났어도 안전하게 폴백됨).

실행: voice_rag_pipecat/.venv/bin/python bot.py -t webrtc
콘솔에 뜨는 로컬 URL을 브라우저로 열면 프리빌트 UI로 연결된다.
"""
import asyncio
import time

from loguru import logger

from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import TTSSpeakFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.processors.audio.vad_processor import VADProcessor
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.services.ollama.llm import OLLamaLLMService
from pipecat.services.whisper.stt import WhisperSTTService
from pipecat.transcriptions.language import Language
from pipecat.transports.base_transport import TransportParams
from pipecat.turns.user_stop import SpeechTimeoutUserTurnStopStrategy
from pipecat.turns.user_turn_strategies import UserTurnStrategies
from pipecat.workers.runner import WorkerRunner

from services.llm_output_cleaner import LLMOutputCleaner
from services.mms_tts_kor_service import MmsTtsKorService
from services.model_select import pick_llm_model
from rag import book_key, review_store
from rag.rag_orchestrator import RagOrchestrator
from rag.rag_query import add_review_to_index
from rag.review_summarizer import summarize_review

OPENING_QUESTION = "안녕하세요, 오늘은 어떤 책을 읽으셨나요?"

OLLAMA_BASE_URL = "http://localhost:11434/v1"

# GPU 여러 장(RTX 4090 x4)이라 TTS를 STT/Ollama와 다른 GPU에 둬서 서로
# 경쟁하지 않게 한다. Whisper/Ollama는 자체적으로 GPU를 선택하므로 그대로 두고,
# 우리가 직접 device를 지정할 수 있는 TTS만 명시적으로 분리.
TTS_DEVICE = "cuda:1"

SYSTEM_PROMPT = (
    "너는 동서양 고전 인터뷰어다. 참가자의 발언을 듣고 자연스러운 후속 질문을 던진다. "
    "참가자가 언급한 책의 줄거리, 등장인물, 주요 장면, 주제의식을 너는 이미 알고 있다. "
    "그 지식을 적극 활용해 특정 인물이나 장면을 구체적으로 짚어 묻는 후속 질문을 만들어라 "
    "(예: 막연히 '어떤 점이 좋았나요'가 아니라 '주인공이 ~하는 장면에서는 어땠나요' 식으로). "
    "다만 잘 모르는 책이거나 확신이 없으면 아는 척 지어내지 말고, 참가자가 방금 한 말에만 "
    "근거해 질문해라. "
    "이건 음성 대화다. 마크다운, 이모지, 목록 기호 없이 자연스러운 구어체 문장으로만 답하라. "
    "답변은 2~4문장 정도로, 대화하듯 자연스러운 길이로 해라. "
    "너의 생각 과정, 분석, '참가자가 ~라고 말했다' 같은 3인칭 서술이나 따옴표로 감싼 "
    "혼잣말은 절대 출력하지 마라. 오직 인터뷰어가 참가자에게 직접 건네는 말만 출력해라."
)


async def bot(runner_args: RunnerArguments):
    transport = await create_transport(
        runner_args,
        {
            "webrtc": lambda: TransportParams(
                audio_in_enabled=True,
                audio_out_enabled=True,
            )
        },
    )

    # start_secs를 0.3 -> 0.5로 올림: LLM이 빨라지면서 봇이 실제로 답변을
    # 말하는 중에 사용자의 짧은 소리(추임새, 숨소리 등)에도 바로 "말하기 시작함"
    # 으로 판정돼 문장이 "박완..." 처럼 중간에 끊기는 현상을 실측으로 확인함
    # (broadcast_interruption이 즉시 발동해 남은 문장 조각만 TTS로 나가버림).
    # 0.5초로 늘려 짧은 잡음/숨소리에 의한 오검출을 줄인다.
    #
    # stop_secs를 0.6 -> 1.0으로 올림: 긴 문장을 말할 때 쉼표/숨쉬기 같은
    # 자연스러운 중간 휴지가 0.6초를 넘겨 VAD가 문장 중간에 "말 끝남"으로
    # 오판하는 게 실측 확인됨 - 그 뒤에 이어 말한 내용이 다음 턴으로 씹히거나
    # 아예 인식되지 않고 유실됨. 1.0초로 늘려 웬만한 중간 휴지는 버티게 한다.
    vad_analyzer = SileroVADAnalyzer(
        params=VADParams(confidence=0.85, start_secs=0.5, stop_secs=1.0, min_volume=0.6)
    )

    # GPU라 large-v3까지 올려도 지연이 문제되지 않음 (CPU 시절엔 small로
    # 눌러야 했던 것과 대비).
    stt = WhisperSTTService(
        model="large-v3", device="auto", compute_type="float16", language=Language.KO
    )

    # 기본 턴-종료 판단(TurnAnalyzerUserTurnStopStrategy, ML 기반 스마트턴 모델)이
    # VAD stop_secs 튜닝과 무관하게 자체적으로 "말 끝난 것 같다"고 조기 판단해서
    # 문장이 중간에 잘리는 문제가 실제로 있었다. VAD stop 이후 순수 침묵에서만
    # 기다리는 SpeechTimeoutUserTurnStopStrategy로 교체해 더 예측 가능하게 만든다.
    context = LLMContext(messages=[{"role": "system", "content": SYSTEM_PROMPT}])
    context_aggregator = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            vad_analyzer=vad_analyzer,
            user_turn_strategies=UserTurnStrategies(
                stop=[SpeechTimeoutUserTurnStopStrategy(user_speech_timeout=1.0)]
            ),
        ),
    )

    llm_model = pick_llm_model()
    llm = OLLamaLLMService(model=llm_model, base_url=OLLAMA_BASE_URL)
    rag = RagOrchestrator()
    cleaner = LLMOutputCleaner()
    tts = MmsTtsKorService(device=TTS_DEVICE)

    pipeline = Pipeline(
        [
            transport.input(),
            VADProcessor(vad_analyzer=vad_analyzer, audio_idle_timeout=3.0),
            stt,
            context_aggregator.user(),
            rag,
            llm,
            cleaner,
            tts,
            transport.output(),
            context_aggregator.assistant(),
        ]
    )

    worker = PipelineWorker(
        pipeline,
        params=PipelineParams(audio_in_sample_rate=16000, audio_out_sample_rate=16000),
    )

    @worker.event_handler("on_pipeline_started")
    async def on_started(task, frame):
        # append_to_context=True(기본값)라 이 질문도 LLM 컨텍스트에 assistant
        # 턴으로 남아, 다음 사용자 발화가 자연스럽게 "책 제목에 대한 답"으로
        # 이어진다. RagOrchestrator는 이 첫 답변을 book_title로 캡처한다.
        await worker.queue_frame(TTSSpeakFrame(text=OPENING_QUESTION))

    @worker.event_handler("on_pipeline_finished")
    async def on_finished(task, frame):
        if not rag.book_title:
            logger.debug("[bot] 책 제목 미확인, 감상문 저장 생략")
            return
        try:
            summary = await asyncio.to_thread(summarize_review, llm_model, context.get_messages())
            if not summary:
                logger.info("[bot] 감상문 저장 생략 (요약할 대화 내용 없음)")
                return
            key = book_key.book_key_from_title(rag.book_title)
            review_store.save_review(book_title=rag.book_title, book_key=key, review_text=summary)

            # 방금 만든 감상문을 ChromaDB에도 색인해 다음 세션부터 RAG가 참고할
            # 수 있게 한다 (되먹임 루프). doc_id는 book_key+타임스탬프로 세션마다
            # 유일하게 만든다.
            doc_id = f"{key}_{int(time.time())}"
            indexed = await asyncio.to_thread(add_review_to_index, rag.book_title, summary, doc_id)

            logger.info(
                f"[bot] 감상문 저장 완료: {rag.book_title} (ISBN={rag.book_isbn}, "
                f"RAG 색인={'성공' if indexed else '실패/건너뜀'})"
            )
        except Exception as e:
            logger.warning(f"[bot] 감상문 저장 실패: {e}")

    runner = WorkerRunner()
    logger.info(f"=== WebRTC 세션 시작 (LLM={llm_model}, STT=large-v3) ===")
    await runner.run(worker)


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()
