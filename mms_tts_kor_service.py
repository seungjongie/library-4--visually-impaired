# -*- coding: utf-8 -*-
"""facebook/mms-tts-kor를 Pipecat TTSService로 감싼 커스텀 구현.

daisy_pipeline/stage2_tts/mms_tts_korean.py의 로직(전역 캐시된 모델 1회 로딩,
문장 -> waveform 합성)을 그대로 이식한다. 블로킹 torch 추론은 asyncio.to_thread로
스레드에 오프로드해서 이벤트 루프를 막지 않게 한다.

GPU 서버 이관: 이 서비스와 WhisperSTTService가 같은 GPU를 두고 경쟁하지 않도록
device를 명시적으로 지정할 수 있게 했다 (기본은 여전히 자동 감지).
"""
import asyncio
import re
from collections.abc import AsyncGenerator

import numpy as np
import torch
from loguru import logger
from transformers import AutoTokenizer, VitsModel

from pipecat.audio.utils import create_stream_resampler
from pipecat.frames.frames import ErrorFrame, Frame, TTSAudioRawFrame
from pipecat.services.settings import TTSSettings
from pipecat.services.tts_service import TTSService

MODEL_ID = "facebook/mms-tts-kor"

# 한글/영문/숫자가 하나도 없는 텍스트("." 같은 구두점만 있는 조각)는 uroman이
# 로마자로 변환할 게 없어 빈 시퀀스를 만들고, 그 상태로 VitsModel에 들어가면
# "narrow(): length must be non-negative" 에러로 죽는다 (실제 발생 확인).
# 합성할 실질적 내용이 없으므로 굳이 모델을 호출하지 않고 건너뛴다.
_HAS_SPEAKABLE_CONTENT = re.compile(r"[가-힣a-zA-Z0-9]")


class MmsTtsKorService(TTSService):
    """facebook/mms-tts-kor 기반 로컬 한국어 TTS 서비스."""

    def __init__(self, *, device: str | None = None, **kwargs):
        super().__init__(
            push_start_frame=True,
            push_stop_frames=True,
            settings=TTSSettings(model=None, voice=None, language=None),
            **kwargs,
        )
        self._device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        logger.info(f"[MmsTtsKorService] {MODEL_ID} 로딩 중... (device={self._device})")
        self._tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
        self._model = VitsModel.from_pretrained(MODEL_ID).to(self._device)
        self._model.eval()
        self._native_sample_rate = self._model.config.sampling_rate
        self._resampler = create_stream_resampler()

        # 첫 합성 호출의 큰 오버헤드(모델 워밍업)를 서비스 초기화 시점으로
        # 옮겨서 대화 중 첫 응답이 불필요하게 느려지지 않게 한다.
        logger.info("[MmsTtsKorService] 워밍업 중...")
        self._synthesize("안녕하세요")
        logger.info("[MmsTtsKorService] 준비 완료")

    def can_generate_metrics(self) -> bool:
        """TTFB/사용량 메트릭 엔진이 지원함을 알린다."""
        return True

    def _synthesize(self, text: str) -> np.ndarray:
        inputs = self._tokenizer(text, return_tensors="pt").to(self._device)
        with torch.no_grad():
            output = self._model(**inputs).waveform
        return output.squeeze().cpu().numpy()

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
        """텍스트를 합성해 TTSAudioRawFrame으로 yield한다."""
        if not _HAS_SPEAKABLE_CONTENT.search(text):
            logger.debug(f"[MmsTtsKorService] 합성할 내용 없음, 건너뜀: {text!r}")
            return
        try:
            await self.start_tts_usage_metrics(text)
            waveform = await asyncio.to_thread(self._synthesize, text)
            await self.stop_ttfb_metrics()

            audio_int16 = (waveform * 32767).clip(-32768, 32767).astype(np.int16).tobytes()
            audio_data = await self._resampler.resample(
                audio_int16, self._native_sample_rate, self.sample_rate
            )

            yield TTSAudioRawFrame(
                audio=audio_data,
                sample_rate=self.sample_rate,
                num_channels=1,
                context_id=context_id,
            )
        except Exception as e:
            logger.error(f"[MmsTtsKorService] 합성 실패: {e}")
            yield ErrorFrame(error=f"MmsTtsKorService error: {e}")
        finally:
            await self.stop_ttfb_metrics()
