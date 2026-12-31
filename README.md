# Ondok: A Voice Conversation-Based Post-Reading Interview Service

English | [한국어](README.ko.md)

This is the backend of a real-time voice pipeline for a service that lets visually impaired users,
after reading library materials, complete a post-reading interview through voice conversation alone,
without touching a screen, and builds up the results as written reflections. It connects
STT → RAG → LLM → TTS on top of the [Pipecat](https://github.com/pipecat-ai/pipecat) framework.

The frontend is not included in this repository. It was designed in Figma and is attached to a separate report.

## Pipeline

```
WebRTC input (SmallWebRTCTransport)
  → VADProcessor (Silero VAD, automatic silence/speech detection + barge-in)
  → WhisperSTTService (faster-whisper, large-v3, local)
  → context_aggregator.user()
  → RagOrchestrator (LangGraph: decides whether this turn needs a RAG lookup)
       ├ First turn: captures the answer to the bot's opening question ("Which book
       │             did you read?") as book_title, and looks up the ISBN through the
       │             National Library of Korea bibliographic API (silently skipped
       │             without an API key)
       └ Later turns: embeds the user's utterance with BGE-M3 (Ollama), searches
                      ChromaDB (scoped by book_title) for similar book reviews,
                      and injects them as context in a system message
  → OLLamaLLMService (EXAONE, served locally by Ollama)
  → LLMOutputCleaner (removes reasoning (<think>/<thought>) blocks, strips markdown/emoji)
  → MmsTtsKorService (custom TTS using facebook/mms-tts-kor)
  → WebRTC output
  → context_aggregator.assistant()

At session end (on_pipeline_finished): the whole conversation is summarized into a
first-person reflection by the participant and saved to SQLite (reviews.db) with a book_key.
```

## File Structure

```
bot.py                          # Main entry point: pipeline assembly + session start/end events
services/
  model_select.py               # Picks the highest-priority LLM among the models actually pulled
  llm_output_cleaner.py         # Cleans reasoning blocks (</think>, </thought>), markdown, emoji
  mms_tts_kor_service.py        # Custom implementation wrapping facebook/mms-tts-kor as a Pipecat TTSService
rag/
  rag_query.py                  # Similar-review search in ChromaDB (supports book_title scoping)
  rag_orchestrator.py           # LangGraph: decides whether RAG is needed + captures the title on turn one
  book_lookup.py                # Title -> ISBN lookup via the National Library of Korea bibliographic API
  book_key.py                   # Title normalization + hash key generation (for the reflection DB)
  review_store.py               # Saves and reads reflections in SQLite
  review_summarizer.py          # Summarizes the conversation into a first-person reflection at session end
ollama/
  Modelfile.exaone3_5_32b_voice # Custom Ollama tag for the chosen LLM (see "LLM Model" below)
```

## Getting Started

```bash
# 1) Python environment (e.g. conda)
conda create -n voice_rag_pipecat python=3.11
conda activate voice_rag_pipecat
pip install -r requirements.txt

# 2) Prepare Ollama models (see "LLM Model" below)
ollama create exaone3.5-32b-voice -f ollama/Modelfile.exaone3_5_32b_voice
ollama pull bge-m3

# 3) (Optional) For ISBN lookup, set your National Library of Korea bibliographic API key
export VOICE_RAG_NL_CERT_KEY=<your API key>

# 4) Run
python bot.py -t webrtc --host 0.0.0.0 --port 7860
```

Open `http://<server IP>:7860` in a browser to test with Pipecat's prebuilt UI.

## LLM Model

The model finally adopted is `exaone3.5-32b-voice`, a custom tag based on the official
`exaone3.5:32b` tag with `num_ctx=4096` and `repeat_penalty=1.2`
(`ollama/Modelfile.exaone3_5_32b_voice`). In our measurements it returned a single clean answer
every time within 0.6–2 seconds (no repetition, meta-commentary or stray tags).

## Book Identification and ISBN Lookup

With no frontend, users cannot select a book on screen. So when a session starts, the bot first
asks aloud, "Which book did you read today?", and captures the answer (the speech recognition
result) as the book title. With this title:

1. The ISBN is looked up through the National Library of Korea's SEOJI bibliographic API
   (`VOICE_RAG_NL_CERT_KEY` environment variable). Without a key, this step is silently
   skipped and only the title is used.
2. The ChromaDB query first filters on the `도서명` (book title) metadata field. If no review
   matches, it searches again without the filter, so that RAG is not blocked when STT
   transcribes the title slightly differently.

> The cold-start source data (`coldstart_data/dongseo_book_review_raw.csv`) has no ISBNs.
> Because author names are hard to capture reliably by voice, `book_key.py` hashes only the
> title to create the key (`book_key`) used for saving reflections.

## Embeddings and Cold-Start Data

For RAG search, `embed()` in `rag/rag_query.py` embeds the user's utterance with Ollama's
`bge-m3` model. The review vectors stored in ChromaDB must be embedded with the same model
(BGE-M3) for cosine similarity to be meaningful.

The cold-start source is public book review data from Korea East-West Power Co., Ltd.
(`coldstart_data/dongseo_book_review_raw.csv`). This repository includes the one-off pipeline:
preprocessing → BGE-M3 embedding → loading into ChromaDB.

```
coldstart_data/
  dongseo_book_review_raw.csv    # Original public data (encoding restored)
  clean_reviews.py               # Step 1: rule-based cleaning (remove duplicates/blanks, tidy whitespace)
  dongseo_book_review_clean.csv  # Cleaned output
  enrich_and_import.py           # Step 2: add sentiment_tags with an LLM (qwen2.5:7b)
                                 # + BGE-M3 embedding + load into ChromaDB (book_reviews_coldstart)
```

The LLM does not rewrite the review text. It matters that these were written by real readers,
and rewriting risks hallucination and distortion. The LLM only adds `sentiment_tags` (2–4
emotion/topic keywords) to each review, which are used to make the RAG context more specific.
If `chroma_db/` already holds data, it is used as is; otherwise the service carries on without
RAG (empty context). While running, the service also indexes new documents into ChromaDB,
as described under "Saving Reflections" below.

## Saving Reflections

When a session ends (`on_pipeline_finished`), Ollama is asked once more to summarize the whole
conversation into a first-person reflection (3–5 sentences), which is saved with
`book_title`/`book_key` in `reviews.db` (SQLite; the path can be changed with the
`VOICE_RAG_REVIEW_DB` environment variable). Saving is skipped if the book title was not
identified or there was no substantive conversation.

Right after saving, `add_review_to_index()` in `rag/rag_query.py` embeds the same reflection
with BGE-M3 and indexes it in ChromaDB (a feedback loop), so that from the next session on it
can be retrieved when the same book comes up. It is tagged with the metadata
`source_detail: "서비스감상문"` ("service reflection") to keep it distinct from the cold-start
public data. Indexing is attempted separately after the reviews.db save, and failures (such as
an embedding server connection error) are silently skipped without raising. The reflection is
not lost, since it has already been saved to reviews.db.
