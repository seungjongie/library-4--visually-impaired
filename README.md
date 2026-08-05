# 보이스북 빌리지 — 음성 대화 기반 독후 인터뷰 서비스 (백엔드)

시각장애인 사용자가 도서관 자료를 읽은 뒤, 화면 조작 없이 음성 대화만으로
독후 인터뷰를 진행하고 그 결과가 감상문 형태로 축적되도록 지원하는 서비스의
실시간 음성 파이프라인 백엔드입니다. [Pipecat](https://github.com/pipecat-ai/pipecat)
프레임워크 위에 STT → RAG → LLM → TTS를 연결했습니다.

## 파이프라인

```
WebRTC 입력 (SmallWebRTCTransport)
  → VADProcessor (Silero VAD, 무음/발화 자동 감지 + 바지-인)
  → WhisperSTTService (faster-whisper, large-v3, 로컬)
  → context_aggregator.user()
  → RagOrchestrator (LangGraph: 이 턴에 RAG 조회가 필요한지 판단)
       └ 필요시 ChromaDB에서 유사 독서후기 검색 → 시스템 메시지로 컨텍스트 주입
  → OLLamaLLMService (EXAONE, Ollama 로컬 서빙)
  → LLMOutputCleaner (추론(<think>/<thought>) 블록 제거, 마크다운/이모지 정제)
  → MmsTtsKorService (facebook/mms-tts-kor 커스텀 TTS)
  → WebRTC 출력
  → context_aggregator.assistant()
```

## 파일 구성

| 파일 | 역할 |
| --- | --- |
| `bot.py` | 메인 진입점. `pipecat-ai` 개발용 러너로 WebRTC 시그널링을 맡기고 파이프라인을 조립한다. |
| `model_select.py` | 세션 시작 시 Ollama에 실제로 pull된 모델 중 우선순위가 가장 높은 LLM을 자동 선택한다. |
| `llm_output_cleaner.py` | LLM 스트리밍 출력에서 추론 블록(`</think>`/`</thought>`)과 마크다운/이모지를 걸러 TTS로 넘긴다. |
| `mms_tts_kor_service.py` | `facebook/mms-tts-kor`를 Pipecat `TTSService` 인터페이스로 감싼 커스텀 TTS 구현. |
| `rag_query.py` | ChromaDB(`book_reviews_coldstart`)에서 의미 유사 독서후기를 검색하는 래퍼. 데이터가 없으면 예외 없이 빈 결과를 반환한다. |
| `rag_orchestrator.py` | LangGraph 기반: 사용자 턴마다 RAG 조회 필요 여부를 판단하고 컨텍스트를 보강한다. |
| `Modelfile.*` | Ollama 커스텀 모델 태그 정의 (아래 "LLM 모델" 참고). |

## 실행 방법

```bash
# 1) Python 환경 (예: conda)
conda create -n voice_rag_pipecat python=3.11
conda activate voice_rag_pipecat
pip install -r requirements.txt

# 2) Ollama 모델 준비 (아래 "LLM 모델" 절 참고)
ollama create exaone3.5-32b-voice -f Modelfile.exaone3_5_32b_voice
ollama pull bge-m3

# 3) 실행
python bot.py -t webrtc --host 0.0.0.0 --port 7860
```

브라우저에서 `http://<서버IP>:7860`으로 접속하면 pipecat 프리빌트 UI로 테스트할 수 있습니다.

## LLM 모델

기본 우선순위는 `model_select.py`의 `PREFERRED_MODELS`에 정의되어 있으며, 1순위는
`exaone3.5-32b-voice`(공식 `exaone3.5:32b` 태그를 기반으로 `num_ctx=4096`,
`repeat_penalty=1.2`로 조정한 커스텀 태그)입니다.

커뮤니티 배포판 `ingu627/exaone4.0:32b` 기반 태그들(`exaone4.0-32b-voice` 등)은
실사용 중 `repeat_penalty`가 사실상 꺼져 있어 응답이 반복 루프에 빠지거나,
`<thought>`/`</thought>` 추론 태그가 깨지는(예: `</thought >`) 문제가 실측으로
확인되어 우선순위를 낮췄습니다. 자세한 튜닝 근거는 각 `Modelfile.*` 파일과
`model_select.py` 주석을 참고하세요.

## 알려진 제약 (구현 안 됨)

- **RAG 데이터**: `chroma_db`에 실제 독서후기 데이터가 없으면 RAG는 조용히
  비활성화됩니다 (예외 없이 빈 결과 반환). 콜드스타트 데이터를
  `chroma_db/`(또는 `VOICE_RAG_CHROMA_DIR` 환경변수 경로)에 적재해야 동작합니다.
- **ISBN 기반 도서 스코핑**: 현재 RAG는 컬렉션 전체를 의미 검색하며, 특정
  도서(ISBN)로 필터링하는 기능은 구현되어 있지 않습니다.
- **감상문 영속 저장**: 대화 내용을 별도 DB에 감상문으로 저장하는 기능은 아직
  없습니다 (세션 중 컨텍스트로만 유지됨).
- **프론트엔드**: React 클라이언트는 없으며, pipecat 프리빌트 UI로만 테스트합니다.
