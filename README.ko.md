# 온독 — 음성 대화 기반 독후 인터뷰 서비스 

[English](README.md) | 한국어

시각장애인 사용자가 도서관 자료를 읽은 뒤, 화면 조작 없이 음성 대화만으로
독후 인터뷰를 진행하고 그 결과가 감상문 형태로 축적되도록 지원하는 서비스의
실시간 음성 파이프라인 백엔드입니다. [Pipecat](https://github.com/pipecat-ai/pipecat)
프레임워크 위에 STT → RAG → LLM → TTS를 연결했습니다.

프론트엔드는 이 저장소에 포함되어 있지 않습니다 — Figma로 디자인했으며 별도
보고서에 첨부되어 있습니다.

## 파이프라인

```
WebRTC 입력 (SmallWebRTCTransport)
  → VADProcessor (Silero VAD, 무음/발화 자동 감지 + 바지-인)
  → WhisperSTTService (faster-whisper, large-v3, 로컬)
  → context_aggregator.user()
  → RagOrchestrator (LangGraph: 이 턴에 RAG 조회가 필요한지 판단)
       ├ 첫 턴: 세션 시작 시 봇이 먼저 물어본 "어떤 책 읽으셨나요?"에 대한
       │        답을 book_title로 캡처하고, 국립중앙도서관 서지정보 API로
       │        ISBN을 조회한다 (인증키 없으면 조용히 건너뜀)
       └ 이후 턴: 사용자 발화를 BGE-M3(Ollama)로 임베딩해 book_title로 스코핑한
                  ChromaDB에서 유사 독서후기 검색 → 시스템 메시지로 컨텍스트 주입
  → OLLamaLLMService (EXAONE, Ollama 로컬 서빙)
  → LLMOutputCleaner (추론(<think>/<thought>) 블록 제거, 마크다운/이모지 정제)
  → MmsTtsKorService (facebook/mms-tts-kor 커스텀 TTS)
  → WebRTC 출력
  → context_aggregator.assistant()

세션 종료 시(on_pipeline_finished): 전체 대화를 참가자 1인칭 감상문으로 요약해
book_key와 함께 SQLite(reviews.db)에 저장한다.
```

## 파일 구성

```
bot.py                          # 메인 진입점. 파이프라인 조립 + 세션 시작/종료 이벤트 처리
services/
  model_select.py               # 실제 pull된 모델 중 우선순위가 가장 높은 LLM 자동 선택
  llm_output_cleaner.py         # 추론 블록(</think>, </thought>)·마크다운·이모지 정제
  mms_tts_kor_service.py        # facebook/mms-tts-kor를 Pipecat TTSService로 감싼 커스텀 구현
rag/
  rag_query.py                  # ChromaDB 유사 독서후기 검색 (book_title 스코핑 지원)
  rag_orchestrator.py           # LangGraph: RAG 필요 여부 판단 + 첫 턴에 책 제목 캡처
  book_lookup.py                # 국립중앙도서관 서지정보 API로 제목 -> ISBN 조회
  book_key.py                   # 책 제목 정규화 + 해시 키 생성 (감상문 DB용)
  review_store.py               # 감상문 SQLite 저장/조회
  review_summarizer.py          # 세션 종료 시 대화 기록을 1인칭 감상문으로 요약
ollama/
  Modelfile.exaone3_5_32b_voice # 최종 채택 LLM의 Ollama 커스텀 태그 정의 (아래 "LLM 모델" 참고)
```

## 실행 방법

```bash
# 1) Python 환경 (예: conda)
conda create -n voice_rag_pipecat python=3.11
conda activate voice_rag_pipecat
pip install -r requirements.txt

# 2) Ollama 모델 준비 (아래 "LLM 모델" 절 참고)
ollama create exaone3.5-32b-voice -f ollama/Modelfile.exaone3_5_32b_voice
ollama pull bge-m3

# 3) (선택) ISBN 조회를 쓰려면 국립중앙도서관 서지정보 API 인증키 설정
export VOICE_RAG_NL_CERT_KEY=<발급받은 인증키>

# 4) 실행
python bot.py -t webrtc --host 0.0.0.0 --port 7860
```

브라우저에서 `http://<서버IP>:7860`으로 접속하면 pipecat 프리빌트 UI로 테스트할 수 있습니다.

## LLM 모델

최종 채택 모델은 `exaone3.5-32b-voice`(공식 `exaone3.5:32b` 태그를 기반으로
`num_ctx=4096`, `repeat_penalty=1.2`로 조정한 커스텀 태그, `ollama/Modelfile.
exaone3_5_32b_voice`)입니다. 실측 결과 0.6~2초 만에 매번 깔끔한 단일 답변을
내놓았습니다 (반복/메타발언/이상한 태그 없음).

## 책 식별 및 ISBN 조회

프론트엔드가 없어 화면으로 책을 선택할 수 없으므로, 세션이 시작되면 봇이 먼저
"오늘은 어떤 책을 읽으셨나요?"라고 음성으로 물어보고, 그 답변(음성 인식 결과)을
책 제목으로 캡처합니다. 이 제목으로:

1. 국립중앙도서관 서지정보 유통지원시스템(SEOJI) API(`VOICE_RAG_NL_CERT_KEY`
   환경변수)로 ISBN을 조회합니다. 인증키가 없으면 조용히 건너뛰고 제목만
   사용합니다.
2. ChromaDB 조회 시 `도서명` 메타데이터로 먼저 필터링하고, 일치하는 리뷰가
   없으면 필터 없이 재검색합니다 (제목 표현이 STT로 살짝 달라져도 RAG 자체가
   막히지 않도록).

> 콜드스타트 원본(`coldstart_data/dongseo_book_review_raw.csv`)에는 애초에
> ISBN이 없습니다. `book_key.py`는 저자명까지 음성으로 안정적으로 받기
> 어려워 도서명만 해시해 감상문 저장용 키(`book_key`)를 만듭니다.

## 임베딩 · 콜드스타트 데이터

RAG 검색 시 사용자 발화는 `rag/rag_query.py`의 `embed()`가 Ollama의 `bge-m3`
모델로 임베딩합니다. ChromaDB에 실제로 쌓여있는 독서후기 벡터도 반드시 같은
모델(BGE-M3)로 임베딩되어 있어야 코사인 유사도 비교가 의미가 있습니다.

콜드스타트 원본은 독서후기 공공데이터(한국동서발전㈜, `coldstart_data/
dongseo_book_review_raw.csv`)로, 1회성 전처리 → BGE-M3 임베딩 → ChromaDB 적재
파이프라인이 이 저장소 안에 포함되어 있습니다.

```
coldstart_data/
  dongseo_book_review_raw.csv    # 공공데이터 원본(인코딩 복원 완료)
  clean_reviews.py                # 1단계: 규칙 기반 정제 (중복/빈 값 제거, 공백 정리)
  dongseo_book_review_clean.csv   # 정제 결과
  enrich_and_import.py            # 2단계: LLM(qwen2.5:7b)으로 sentiment_tags 보강
                                   # + BGE-M3 임베딩 + ChromaDB(book_reviews_coldstart) 적재
```

리뷰 원문 자체는 LLM이 다시 쓰지 않습니다 — 실제 독자가 쓴 글이라는 진정성이
중요하고, 재작성은 환각/왜곡 위험이 있기 때문입니다. LLM은 각 리뷰에
`sentiment_tags`(감정·주제 키워드 2~4개)만 새로 붙이며, 이 값은 RAG 컨텍스트를
더 구체적으로 만드는 데 쓰입니다. `chroma_db/`에 이미 데이터가 있으면 그대로
읽어 쓰고, 없으면 서비스가 RAG 없이(빈 컨텍스트로) 계속 진행합니다. 서비스가
살아있는 동안에는 이 저장소 자체도 ChromaDB에 새 문서를 추가로 색인합니다 —
아래 "감상문 저장" 참고.

## 감상문 저장

세션이 끝나면(`on_pipeline_finished`) 전체 대화를 Ollama로 한 번 더 요약 요청해
참가자 1인칭 감상문(3~5문장)을 만들고, `book_title`/`book_key`와 함께
`reviews.db`(SQLite, `VOICE_RAG_REVIEW_DB` 환경변수로 경로 변경 가능)에
저장합니다. 책 제목이 확인되지 않았거나 실질적인 대화가 없었으면 저장을
건너뜁니다.

저장 직후 같은 감상문을 `rag/rag_query.py`의 `add_review_to_index()`가 BGE-M3로
임베딩해 ChromaDB에도 색인합니다(되먹임 루프) — 다음 세션부터 같은 책 이야기가
나오면 이 감상문도 RAG 검색 대상에 포함됩니다. 콜드스타트 공공데이터와 섞이지
않도록 `source_detail: "서비스감상문"` 메타데이터로 구분해뒀습니다. 이 색인은
reviews.db 저장이 끝난 뒤 별도로 시도되며, 실패해도(임베딩 서버 연결 오류 등)
예외를 던지지 않고 조용히 건너뜁니다 — reviews.db 저장 자체는 이미 끝난
상태이므로 감상문이 유실되지는 않습니다.
