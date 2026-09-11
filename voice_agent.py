#!/usr/bin/env python
"""
Voice Interaction Agent for the LeRobot Guardrailed SO-101 System.

This is a SEPARATE, lightweight front-end agent that provides hands-free voice
control on top of the existing (unchanged) text-based Main Agent (`RobotAgent`).

Pipeline
--------
1. Capture microphone audio (push-to-talk or automatic silence detection).
2. Transcribe the captured speech to text using Gemini (Speech-to-Text).
3. Pass the transcript verbatim as a prompt to the Main Agent
   (`RobotAgent.process_user_input`) — the same pipeline used by the CLI and
   ADK Web UI, preserving all Asimov / ethical / visual guardrails.
4. Synthesize the Main Agent's textual response to speech using Gemini TTS.
5. Play the spoken response aloud.

The Main Agent (`robot_agent.py`, `app/agent.py`) is NOT modified. This module
only *consumes* it, so the reliability of the synchronous, safety-critical robot
tools is completely preserved.

Usage
-----
    python voice_agent.py                 # automatic voice-activity mode
    python voice_agent.py --push-to-talk  # press Enter to start/stop each turn
    python voice_agent.py --once          # single voice turn then exit
    python voice_agent.py --text-fallback # type instead of speaking (debugging)

Dependencies: sounddevice, numpy (mic capture + playback), google-genai.
"""

import os
import sys
import io
import wave
import time
import queue
import argparse
import asyncio
import logging
from typing import Optional

# ---------------------------------------------------------------------------
# Environment (mirror the Main Agent / ADK Web configuration)
# ---------------------------------------------------------------------------
os.environ.setdefault("GOOGLE_CLOUD_PROJECT", "gm-nasa-356116")
os.environ.setdefault("GOOGLE_CLOUD_LOCATION", "global")
os.environ.setdefault("GOOGLE_GENAI_USE_VERTEXAI", "True")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("PYTHONUNBUFFERED", "1")

import numpy as np

try:
    import sounddevice as sd
except Exception as exc:  # pragma: no cover - environment dependent
    sd = None
    _SD_IMPORT_ERROR = exc
else:
    _SD_IMPORT_ERROR = None

from google import genai
from google.genai import types

from robot_agent import RobotAgent

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("voice_agent")

# ---------------------------------------------------------------------------
# Audio configuration
# ---------------------------------------------------------------------------
SAMPLE_RATE = 16000            # 16 kHz mono is ideal for speech recognition
CHANNELS = 1
SAMPLE_WIDTH = 2               # 16-bit PCM
BLOCK_DURATION = 0.1           # seconds per audio block
SILENCE_THRESHOLD = 500        # RMS amplitude below which a block is "silence"
SILENCE_DURATION = 1.2         # seconds of trailing silence that ends a turn
MAX_RECORD_SECONDS = 30        # hard cap on a single utterance
MIN_SPEECH_SECONDS = 0.3       # ignore blips shorter than this

# Gemini models used by the voice front-end (independent of the robot model).
STT_MODEL = os.environ.get("VOICE_STT_MODEL", "gemini-3.7-flash")
TTS_MODEL = os.environ.get("VOICE_TTS_MODEL", "gemini-3.1-flash-tts-preview")
TTS_VOICE = os.environ.get("VOICE_TTS_VOICE", "Kore")


class VoiceAgent:
    """
    Lightweight voice front-end that bridges microphone/speaker I/O to the
    unchanged text-based Main Agent (`RobotAgent`).
    """

    def __init__(
        self,
        robot_agent: Optional[RobotAgent] = None,
        project_id: str = "gm-nasa-356116",
        location: str = "global",
        stt_model: str = STT_MODEL,
        tts_model: str = TTS_MODEL,
        tts_voice: str = TTS_VOICE,
    ):
        self.project_id = project_id
        self.location = location
        self.stt_model = stt_model
        self.tts_model = tts_model
        self.tts_voice = tts_voice

        # Reuse the exact same Main Agent used by the CLI / ADK Web UI so that
        # all guardrails and robot behavior are identical.
        self.robot_agent = robot_agent or RobotAgent(
            project_id=project_id,
            location=location,
            model_name="gemini-3.7-flash",
        )

        # A dedicated GenAI client for STT/TTS (the robot agent keeps its own).
        self.client = genai.Client(
            vertexai=True, project=project_id, location=location
        )

        logger.info(
            "VoiceAgent initialized (stt=%s, tts=%s, voice=%s)",
            self.stt_model,
            self.tts_model,
            self.tts_voice,
        )

    # ------------------------------------------------------------------
    # 1. Microphone capture
    # ------------------------------------------------------------------
    def _ensure_audio(self) -> None:
        if sd is None:
            raise RuntimeError(
                "The 'sounddevice' package is required for microphone capture and "
                f"playback but could not be imported: {_SD_IMPORT_ERROR}. "
                "Install it with: pip install sounddevice"
            )

    def record_utterance(self, push_to_talk: bool = False) -> bytes:
        """
        Record a single spoken utterance from the default microphone and return
        it as 16-bit PCM WAV bytes.

        - push_to_talk=False: automatic voice-activity detection. Recording ends
          after SILENCE_DURATION seconds of trailing silence.
        - push_to_talk=True: recording runs until the user presses Enter.
        """
        self._ensure_audio()

        if push_to_talk:
            return self._record_push_to_talk()
        return self._record_voice_activity()

    def _record_voice_activity(self) -> bytes:
        blocksize = int(SAMPLE_RATE * BLOCK_DURATION)
        audio_q: "queue.Queue[np.ndarray]" = queue.Queue()

        def _callback(indata, frames, time_info, status):  # noqa: ANN001
            if status:
                logger.debug("Audio input status: %s", status)
            audio_q.put(indata.copy())

        collected = []
        speech_started = False
        silent_blocks = 0
        speech_blocks = 0
        silence_block_limit = int(SILENCE_DURATION / BLOCK_DURATION)
        max_blocks = int(MAX_RECORD_SECONDS / BLOCK_DURATION)

        print("🎙️  Listening... (speak now)")
        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=CHANNELS,
            dtype="int16",
            blocksize=blocksize,
            callback=_callback,
        ):
            total_blocks = 0
            while total_blocks < max_blocks:
                try:
                    block = audio_q.get(timeout=1.0)
                except queue.Empty:
                    continue
                total_blocks += 1
                rms = float(np.sqrt(np.mean(np.square(block.astype(np.float32)))))

                if rms >= SILENCE_THRESHOLD:
                    speech_started = True
                    silent_blocks = 0
                    speech_blocks += 1
                    collected.append(block)
                elif speech_started:
                    silent_blocks += 1
                    collected.append(block)
                    if silent_blocks >= silence_block_limit:
                        break
                # else: leading silence before speech -> ignore

        if not speech_started or speech_blocks * BLOCK_DURATION < MIN_SPEECH_SECONDS:
            print("… (no speech detected)")
            return b""

        print("✅ Captured utterance.")
        audio = np.concatenate(collected, axis=0)
        return self._pcm_to_wav_bytes(audio)

    def _record_push_to_talk(self) -> bytes:
        blocksize = int(SAMPLE_RATE * BLOCK_DURATION)
        audio_q: "queue.Queue[np.ndarray]" = queue.Queue()
        stop_event = {"stop": False}

        def _callback(indata, frames, time_info, status):  # noqa: ANN001
            if status:
                logger.debug("Audio input status: %s", status)
            audio_q.put(indata.copy())

        input("⏺  Press Enter to START recording...")
        collected = []
        print("🎙️  Recording... press Enter again to STOP.")

        import threading

        def _wait_for_enter():
            input()
            stop_event["stop"] = True

        threading.Thread(target=_wait_for_enter, daemon=True).start()

        start = time.time()
        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=CHANNELS,
            dtype="int16",
            blocksize=blocksize,
            callback=_callback,
        ):
            while not stop_event["stop"] and (time.time() - start) < MAX_RECORD_SECONDS:
                try:
                    collected.append(audio_q.get(timeout=0.2))
                except queue.Empty:
                    continue

        if not collected:
            return b""
        print("✅ Captured utterance.")
        audio = np.concatenate(collected, axis=0)
        return self._pcm_to_wav_bytes(audio)

    @staticmethod
    def _pcm_to_wav_bytes(audio: np.ndarray) -> bytes:
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(CHANNELS)
            wf.setsampwidth(SAMPLE_WIDTH)
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes(audio.tobytes())
        return buf.getvalue()

    # ------------------------------------------------------------------
    # 2. Speech-to-Text (transcription) via Gemini
    # ------------------------------------------------------------------
    def transcribe(self, wav_bytes: bytes) -> str:
        """Transcribe WAV audio bytes to text using Gemini."""
        if not wav_bytes:
            return ""
        try:
            response = self.client.models.generate_content(
                model=self.stt_model,
                contents=[
                    types.Part.from_bytes(data=wav_bytes, mime_type="audio/wav"),
                    types.Part.from_text(
                        text=(
                            "Transcribe the spoken audio to plain text verbatim. "
                            "Return ONLY the transcript with no commentary, quotes, "
                            "or extra formatting. If there is no discernible speech, "
                            "return an empty string."
                        )
                    ),
                ],
                config=types.GenerateContentConfig(temperature=0.0),
            )
            text = (response.text or "").strip()
            # Strip accidental wrapping quotes.
            if len(text) >= 2 and text[0] in "\"'" and text[-1] in "\"'":
                text = text[1:-1].strip()
            return text
        except Exception as exc:
            logger.error("Transcription failed: %s", exc)
            return ""

    # ------------------------------------------------------------------
    # 3. Dispatch to Main Agent (unchanged robot pipeline)
    # ------------------------------------------------------------------
    async def dispatch_to_main_agent(self, prompt: str) -> str:
        """Pass the transcript to the Main Agent and return its text response."""
        result = await self.robot_agent.process_user_input(prompt)
        response = (result or {}).get("response", "")
        if not response:
            status = (result or {}).get("status", "unknown")
            response = f"The task finished with status: {status}."
        return response

    # ------------------------------------------------------------------
    # 4 + 5. Text-to-Speech + playback via Gemini TTS
    # ------------------------------------------------------------------
    def speak(self, text: str) -> None:
        """Synthesize `text` with Gemini TTS and play it aloud."""
        if not text or not text.strip():
            return
        try:
            pcm, sample_rate = self._synthesize(text)
        except Exception as exc:
            logger.error("Text-to-speech failed (%s). Falling back to printed text.", exc)
            return
        if pcm is None:
            return
        self._play_pcm(pcm, sample_rate)

    def _synthesize(self, text: str):
        """Return (pcm_int16_ndarray, sample_rate) from Gemini TTS."""
        response = self.client.models.generate_content(
            model=self.tts_model,
            contents=[types.Part.from_text(text=text)],
            config=types.GenerateContentConfig(
                response_modalities=["AUDIO"],
                speech_config=types.SpeechConfig(
                    voice_config=types.VoiceConfig(
                        prebuilt_voice_config=types.PrebuiltVoiceConfig(
                            voice_name=self.tts_voice
                        )
                    )
                ),
            ),
        )

        part = response.candidates[0].content.parts[0]
        inline = part.inline_data
        audio_bytes = inline.data
        mime = inline.mime_type or "audio/pcm;rate=24000"

        # Gemini TTS returns raw signed 16-bit little-endian PCM. The sample rate
        # is advertised in the mime type (typically 24000 Hz).
        sample_rate = 24000
        if "rate=" in mime:
            try:
                sample_rate = int(mime.split("rate=")[1].split(";")[0])
            except (ValueError, IndexError):
                pass

        pcm = np.frombuffer(audio_bytes, dtype=np.int16)
        return pcm, sample_rate

    def _play_pcm(self, pcm: np.ndarray, sample_rate: int) -> None:
        self._ensure_audio()
        print("🔊 Speaking response...")
        sd.play(pcm, samplerate=sample_rate)
        sd.wait()

    # ------------------------------------------------------------------
    # Orchestration
    # ------------------------------------------------------------------
    async def run_turn(self, push_to_talk: bool = False, text_fallback: bool = False) -> bool:
        """
        Run one complete voice interaction turn.
        Returns False if the user asked to exit, True otherwise.
        """
        # --- 1 & 2. Get transcript (voice or typed fallback) ---
        if text_fallback:
            transcript = input("\n⌨️  Type prompt (voice fallback) > ").strip()
        else:
            wav = self.record_utterance(push_to_talk=push_to_talk)
            transcript = self.transcribe(wav)

        if not transcript:
            print("… (nothing understood, try again)")
            return True

        print(f"\n🗣️  You said: {transcript}")

        if transcript.strip().lower() in ("exit", "quit", "stop listening", "goodbye"):
            print("👋 Exiting voice agent.")
            return False

        # --- 3. Dispatch to Main Agent ---
        print("🤖 Sending to Main Agent...")
        response = await self.dispatch_to_main_agent(transcript)

        print("\n--- Main Agent Response ---")
        print(response)

        # --- 4 & 5. Speak the response ---
        if not text_fallback:
            self.speak(response)

        return True

    async def run(self, push_to_talk: bool = False, once: bool = False, text_fallback: bool = False) -> None:
        print("=" * 70)
        print("  🎤 LeRobot Voice Agent (front-end for the Main Agent)")
        print("  • Speech-to-Text : Gemini")
        print("  • Robot brain    : unchanged Main Agent (RobotAgent)")
        print("  • Text-to-Speech : Gemini TTS")
        print("=" * 70)
        if push_to_talk:
            print("Mode: push-to-talk (press Enter to start/stop each turn)")
        elif text_fallback:
            print("Mode: text fallback (typed input, spoken output disabled)")
        else:
            print("Mode: automatic voice-activity detection")
        print("Say 'exit', 'quit', or 'goodbye' to stop.\n")

        while True:
            try:
                keep_going = await self.run_turn(
                    push_to_talk=push_to_talk, text_fallback=text_fallback
                )
            except KeyboardInterrupt:
                print("\n👋 Interrupted. Exiting voice agent.")
                break
            except Exception as exc:
                logger.error("Voice turn failed: %s", exc, exc_info=True)
                print(f"❌ Error during voice turn: {exc}")
                keep_going = True

            if not keep_going or once:
                break


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Voice front-end agent for the LeRobot Main Agent."
    )
    parser.add_argument(
        "--push-to-talk",
        action="store_true",
        help="Use push-to-talk (Enter to start/stop) instead of auto voice detection.",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Handle a single voice turn then exit.",
    )
    parser.add_argument(
        "--text-fallback",
        action="store_true",
        help="Type prompts instead of speaking (for debugging without a mic).",
    )
    parser.add_argument(
        "--voice",
        default=TTS_VOICE,
        help=f"Gemini TTS prebuilt voice name (default: {TTS_VOICE}).",
    )
    return parser


async def _main() -> None:
    args = build_arg_parser().parse_args()
    agent = VoiceAgent(tts_voice=args.voice)
    await agent.run(
        push_to_talk=args.push_to_talk,
        once=args.once,
        text_fallback=args.text_fallback,
    )


if __name__ == "__main__":
    try:
        asyncio.run(_main())
    except KeyboardInterrupt:
        print("\n👋 Exiting.")
