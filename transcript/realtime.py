"""Real-time microphone transcription using faster-whisper."""

import queue
import tempfile
import threading
import time
import wave
from pathlib import Path
from typing import Optional, Callable

import numpy as np

from transcript.config import TranscriptionConfig
from transcript.transcriber import Transcriber, TranscriptionSegment


class RealtimeTranscriber:
    def __init__(self, config: TranscriptionConfig,
                 on_text: Optional[Callable[[str, float], None]] = None):
        self.config = config
        self.on_text = on_text
        self._transcriber = Transcriber(config)
        self._audio_queue: queue.Queue = queue.Queue()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self.full_text: list[str] = []
        self.sample_rate = 16000
        self.chunk_duration = 5  # seconds per chunk
        self.silence_threshold = 0.01
        self.silence_duration = 1.5  # seconds of silence to trigger transcription

    def start(self) -> None:
        try:
            import sounddevice as sd
        except ImportError:
            raise ImportError("sounddevice not installed. Run: pip install sounddevice")

        self._transcriber.load_model()
        self._running = True
        self._audio_buffer = np.array([], dtype=np.float32)
        self._last_speech_time = time.time()

        self._thread = threading.Thread(target=self._process_loop, daemon=True)
        self._thread.start()

        def audio_callback(indata, frames, time_info, status):
            if self._running:
                self._audio_queue.put(indata.copy().flatten())

        self._stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype="float32",
            blocksize=int(self.sample_rate * 0.5),
            callback=audio_callback,
        )
        self._stream.start()

    def stop(self) -> str:
        self._running = False
        if hasattr(self, "_stream"):
            self._stream.stop()
            self._stream.close()
        if self._thread:
            self._thread.join(timeout=5)

        # Process remaining buffer
        if len(self._audio_buffer) > self.sample_rate:
            self._transcribe_buffer()

        return " ".join(self.full_text)

    def _process_loop(self) -> None:
        while self._running:
            try:
                chunk = self._audio_queue.get(timeout=0.5)
                self._audio_buffer = np.concatenate([self._audio_buffer, chunk])

                # Check if chunk has speech
                rms = np.sqrt(np.mean(chunk ** 2))
                if rms > self.silence_threshold:
                    self._last_speech_time = time.time()

                # Transcribe when we have enough silence after speech
                buffer_duration = len(self._audio_buffer) / self.sample_rate
                silence_elapsed = time.time() - self._last_speech_time

                if buffer_duration >= self.chunk_duration and silence_elapsed >= self.silence_duration:
                    self._transcribe_buffer()
                elif buffer_duration >= 30:  # Force transcription at 30s
                    self._transcribe_buffer()

            except queue.Empty:
                continue

    def _transcribe_buffer(self) -> None:
        if len(self._audio_buffer) < self.sample_rate:
            return

        # Save buffer to temp WAV
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        with wave.open(tmp.name, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(self.sample_rate)
            audio_int16 = (self._audio_buffer * 32767).astype(np.int16)
            wf.writeframes(audio_int16.tobytes())

        try:
            result = self._transcriber.transcribe(Path(tmp.name))
            if result.text.strip():
                self.full_text.append(result.text.strip())
                if self.on_text:
                    elapsed = len(self._audio_buffer) / self.sample_rate
                    self.on_text(result.text.strip(), elapsed)
        except Exception:
            pass
        finally:
            Path(tmp.name).unlink(missing_ok=True)
            self._audio_buffer = np.array([], dtype=np.float32)
