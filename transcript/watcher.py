"""Watch folder for automatic transcription of new files."""

import time
import threading
from pathlib import Path
from typing import Optional, Callable

from transcript.config import TranscriptionConfig, SUPPORTED_MEDIA_EXTENSIONS
from transcript.transcriber import Transcriber
from transcript.exporters import save_result
from transcript.utils import generate_output_path


class FolderWatcher:
    def __init__(
        self,
        watch_dir: Path,
        config: TranscriptionConfig,
        output_dir: Optional[Path] = None,
        on_file_found: Optional[Callable[[Path], None]] = None,
        on_file_done: Optional[Callable[[Path, list[Path]], None]] = None,
        on_error: Optional[Callable[[Path, Exception], None]] = None,
    ):
        self.watch_dir = Path(watch_dir)
        self.config = config
        self.output_dir = output_dir
        self.on_file_found = on_file_found
        self.on_file_done = on_file_done
        self.on_error = on_error
        self._observer = None
        self._transcriber = None
        self._processed: set[str] = set()
        self._running = False

    def start(self) -> None:
        try:
            from watchdog.observers import Observer
            from watchdog.events import FileSystemEventHandler
        except ImportError:
            raise ImportError("watchdog not installed. Run: pip install watchdog")

        self._transcriber = Transcriber(self.config)
        self._transcriber.load_model()

        watcher = self

        class Handler(FileSystemEventHandler):
            def on_created(self, event):
                if event.is_directory:
                    return
                path = Path(event.src_path)
                if path.suffix.lower() in SUPPORTED_MEDIA_EXTENSIONS:
                    # Wait for file to finish writing
                    threading.Thread(
                        target=watcher._process_file, args=(path,), daemon=True
                    ).start()

        self._running = True
        self._observer = Observer()
        self._observer.schedule(Handler(), str(self.watch_dir), recursive=False)
        self._observer.start()

        # Also process existing files
        for f in self.watch_dir.iterdir():
            if f.suffix.lower() in SUPPORTED_MEDIA_EXTENSIONS:
                if str(f) not in self._processed:
                    threading.Thread(
                        target=self._process_file, args=(f,), daemon=True
                    ).start()

    def stop(self) -> None:
        self._running = False
        if self._observer:
            self._observer.stop()
            self._observer.join()

    def _wait_for_file(self, path: Path, timeout: int = 60) -> bool:
        """Wait until file stops growing (finished writing)."""
        prev_size = -1
        waited = 0
        while waited < timeout:
            try:
                size = path.stat().st_size
                if size == prev_size and size > 0:
                    return True
                prev_size = size
            except OSError:
                return False
            time.sleep(2)
            waited += 2
        return True

    def _process_file(self, path: Path) -> None:
        path_str = str(path)
        if path_str in self._processed:
            return
        self._processed.add(path_str)

        if not self._wait_for_file(path):
            return

        if self.on_file_found:
            self.on_file_found(path)

        try:
            result = self._transcriber.transcribe_media(path)
            output_paths = []
            for fmt in self.config.output_formats:
                out = generate_output_path(path, fmt, self.output_dir)
                save_result(result, fmt, out)
                output_paths.append(out)

            if self.on_file_done:
                self.on_file_done(path, output_paths)

        except Exception as e:
            if self.on_error:
                self.on_error(path, e)
