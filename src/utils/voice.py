import queue
import shutil
import subprocess
import threading
import time


class VoiceSpeaker:
    def __init__(self, rate=0, volume=100):
        self.queue = queue.Queue()
        self.enabled = True
        self.rate = rate
        self.volume = volume

        self.powershell = shutil.which("powershell") or shutil.which("powershell.exe")

        if self.powershell is None:
            print("PowerShell not found. Voice will not work.")

        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()

    def _create_pyttsx3_engine(self):
        try:
            import pyttsx3

            engine = pyttsx3.init()
            engine.setProperty("rate", 165 + int(self.rate * 10))
            engine.setProperty("volume", max(0.0, min(1.0, self.volume / 100)))
            return engine
        except Exception as e:
            print(f"pyttsx3 init failed, fallback to PowerShell voice: {e}")
            return None

    def _escape_text(self, text):
        # Escape dấu ' cho PowerShell string
        return str(text).replace("'", "''")

    def _speak_windows(self, text):
        if self.powershell is None:
            return

        safe_text = self._escape_text(text)

        command = f"""
Add-Type -AssemblyName System.Speech
$speaker = New-Object System.Speech.Synthesis.SpeechSynthesizer
$speaker.Rate = {self.rate}
$speaker.Volume = {self.volume}
$speaker.Speak('{safe_text}')
"""

        subprocess.run(
            [
                self.powershell,
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-Command",
                command,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    def _worker(self):
        engine = self._create_pyttsx3_engine()

        while True:
            text = self.queue.get()

            if text is None:
                self.queue.task_done()
                break

            if self.enabled:
                try:
                    if engine is not None:
                        engine.say(str(text))
                        engine.runAndWait()
                    else:
                        self._speak_windows(text)
                except Exception as e:
                    print(f"Voice error: {e}")
                    self._speak_windows(text)

            self.queue.task_done()

    def say(self, text):
        if self.enabled:
            self.queue.put(text)

    def toggle(self):
        self.enabled = not self.enabled
        return self.enabled

    def stop(self, wait=True):
        self.queue.put(None)

        if wait:
            self.queue.join()
            deadline = time.time() + 3

            while self.thread.is_alive() and time.time() < deadline:
                self.thread.join(timeout=0.1)
