"""LipsyncProcessor for handling mouth animations based on the audio input."""

from __future__ import annotations

import asyncio
import json
import logging
import os
from typing import List, Optional

import ctypes.util

import numpy as np
import torch
from bournemouth_aligner import PhonemeTimestampAligner

from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.frames.frames import (
    Frame,
    TTSAudioRawFrame,
    TTSTextFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
)
from pipecat.processors.frameworks.rtvi import RTVIServerMessageFrame

from ...utils.device_utils import get_best_device

logger = logging.getLogger(__name__)


class LipsyncProcessor(FrameProcessor):
    """Processor for handling lipsync animations based on audio input."""

    AUDIO_OUTPUT_DELAY = 0.0  # seconds; adjust if additional buffer is needed

    PHONEME_VISEME_MAP_PATH = os.path.abspath(
        os.path.join(
            os.path.dirname(__file__),
            "..",
            "..",
            "..",
            "assets",
            "phoneme_oculusviseme_map.json",
        )
    )

    def __init__(self):
        super().__init__()

        self.device = get_best_device(options=["cuda", "cpu"])
        self._ensure_espeak_backend()
        aligner_device = "cuda" if self.device.type == "cuda" else "cpu"
        self.aligner = PhonemeTimestampAligner(preset="en-us", device=aligner_device)
        self.viseme_map = self._load_viseme_map()

        self._reset_state()

    def _load_viseme_map(self) -> dict:
        """Load the phoneme-viseme mapping from a JSON file."""
        with open(self.PHONEME_VISEME_MAP_PATH, "r", encoding="utf-8") as f:
            return json.load(f)

    def _reset_state(self):
        self.audio_chunks: List[torch.Tensor] = []
        self.audio_sample_rate: Optional[int] = None
        self.audio_num_channels: Optional[int] = None
        self.collected_text: str = ""
        self.received_tts_stop: bool = False
        self.viseme_emitted: bool = False
        self.buffered_audio_frames: List[TTSAudioRawFrame] = []

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, TTSStartedFrame):
            self._reset_state()
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, TTSAudioRawFrame):
            self._append_audio_chunk(frame)
            return

        if isinstance(frame, TTSStoppedFrame):
            self.received_tts_stop = True
            viseme_events = await self._align_visemes()
            if viseme_events:
                await self._push_viseme_event(viseme_events, direction)
                if self.AUDIO_OUTPUT_DELAY > 0:
                    await asyncio.sleep(self.AUDIO_OUTPUT_DELAY)

            await self._flush_audio_frames(direction)
            await self.push_frame(frame, direction)
            self._reset_state()
            return

        if isinstance(frame, TTSTextFrame):
            self.collected_text += frame.text
            await self.push_frame(frame, direction)
            return

        await self.push_frame(frame, direction)

    def _append_audio_chunk(self, frame: TTSAudioRawFrame):
        if self.audio_sample_rate is None:
            self.audio_sample_rate = frame.sample_rate
            self.audio_num_channels = frame.num_channels
        elif frame.sample_rate != self.audio_sample_rate:
            logger.warning(
                "Received audio chunk with sample rate %s (expected %s).",
                frame.sample_rate,
                self.audio_sample_rate,
            )

        chunk = np.frombuffer(frame.audio, dtype=np.int16).astype(np.float32)
        if frame.num_channels and frame.num_channels > 1:
            chunk = chunk.reshape(-1, frame.num_channels).mean(axis=1)
        chunk = torch.from_numpy(chunk / 32768.0).unsqueeze(0)
        self.audio_chunks.append(chunk)
        self.buffered_audio_frames.append(frame)

    def _build_waveform(self) -> Optional[torch.Tensor]:
        if not self.audio_chunks:
            return None
        return torch.cat(self.audio_chunks, dim=1)

    async def _align_visemes(self) -> Optional[dict]:
        if (
            self.viseme_emitted
            or not self.received_tts_stop
            or not self.collected_text.strip()
            or not self.buffered_audio_frames
        ):
            return None

        waveform = self._build_waveform()
        if waveform is None or waveform.numel() == 0:
            return None

        waveform = waveform.to(torch.device("cpu"))
        sample_rate = self.audio_sample_rate or self.aligner.sample_rate

        try:
            audio_wav = self.aligner.load_audio(waveform, sr=sample_rate)
            timestamps = await asyncio.to_thread(
                self.aligner.process_sentence,
                self.collected_text,
                audio_wav,
                None,
                False,
                None,
                True,
                False,
            )
        except Exception as exc:  # pragma: no cover - alignment failures should be rare
            logger.exception("Failed to align phonemes using Bournemouth Forced Aligner: %s", exc)
            self.viseme_emitted = True
            return None

        phoneme_segments = self._extract_phoneme_segments(timestamps)
        if not phoneme_segments:
            self.viseme_emitted = True
            return None

        viseme_events = self._phoneme_segments_to_viseme_events(phoneme_segments)
        if not viseme_events["visemes"]:
            self.viseme_emitted = True
            return None

        self.viseme_emitted = True
        return viseme_events

    def _ensure_espeak_backend(self):
        if "PHONEMIZER_ESPEAK_LIBRARY" not in os.environ:
            lib_path = ctypes.util.find_library("espeak-ng") or ctypes.util.find_library("espeak")
            if lib_path:
                os.environ["PHONEMIZER_ESPEAK_LIBRARY"] = lib_path
            else:
                raise RuntimeError(
                    "espeak-ng shared library not found. Please install espeak-ng (e.g. `brew install espeak-ng`) "
                    "or set PHONEMIZER_ESPEAK_LIBRARY to the full path of libespeak-ng."
                )

    def _extract_phoneme_segments(self, timestamps: dict) -> List[dict]:
        segments = timestamps.get("segments", [])
        if not segments:
            return []

        first_segment = segments[0]
        phoneme_ts = first_segment.get("phoneme_ts", [])
        phoneme_segments: List[dict] = []

        for entry in phoneme_ts:
            start = float(entry.get("start_ms", 0.0)) / 1000.0
            end = float(entry.get("end_ms", 0.0)) / 1000.0
            if end <= start:
                continue
            phoneme_segments.append(
                {
                    "phoneme": entry.get("phoneme_label", ""),
                    "start": start,
                    "end": end,
                    "confidence": float(entry.get("confidence", 0.0)),
                }
            )

        return phoneme_segments

    def _phoneme_segments_to_viseme_events(self, phoneme_segments: List[dict]) -> dict:
        """Map phonemes to visemes with durations and return structured arrays."""
        visemes: List[str] = []
        vtimes: List[float] = []
        vdurations: List[float] = []

        for segment in phoneme_segments:
            phoneme_label = segment.get("phoneme", "").lower()
            viseme_candidates = self.viseme_map.get(phoneme_label, [None])
            viseme_id = viseme_candidates[-1]

            start_ms = segment["start"] * 1000.0
            end_ms = segment["end"] * 1000.0
            duration_ms = max(end_ms - start_ms, 0.0)

            if viseme_id is None or duration_ms <= 0.0:
                continue

            visemes.append(viseme_id)
            vtimes.append(start_ms)
            vdurations.append(duration_ms)

        total_duration = phoneme_segments[-1]["end"] if phoneme_segments else 0.0

        return {
            "visemes": visemes,
            "vtimes": vtimes,
            "vdurations": vdurations,
            "duration": total_duration,
        }

    async def _push_viseme_event(self, viseme_events: dict, direction: FrameDirection):
        await self.push_frame(
            RTVIServerMessageFrame(
                data={"type": "visemes-event", "payload": viseme_events}
            ),
            direction,
        )

    async def _flush_audio_frames(self, direction: FrameDirection):
        if not self.buffered_audio_frames:
            return

        for frame in self.buffered_audio_frames:
            await self.push_frame(frame, direction)

        self.buffered_audio_frames.clear()
        self.audio_chunks.clear()
        self.audio_sample_rate = None
        self.audio_num_channels = None
