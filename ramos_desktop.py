# ramos_desktop.py — Final GUI with macOS `say` TTS and OpenAI chat
# -------------------------------------------------------------------
# Requisitos:
# pip install PyQt5 sounddevice numpy pydub openai
# brew install ffmpeg   # para pydub
# Exporta tu clave OpenAI en la terminal donde ejecutes: export OPENAI_API_KEY="sk-..."

import sys
import os
import io
import time
import threading
import socket
import wave

from PyQt5.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout, QLabel,
    QPushButton, QTextEdit, QLineEdit, QCheckBox, QMessageBox
)
from PyQt5.QtCore import Qt, pyqtSignal, QThread
from PyQt5.QtGui import QPixmap

import numpy as np
import sounddevice as sd
from pydub import AudioSegment
from openai import OpenAI

# -------------------- CONFIG --------------------
LOGO_PATH = "/mnt/data/Captura de pantalla 2025-11-20 a la(s) 11.04.44 p.m..png"  # archivo subido
SAMPLE_RATE = 16000
FULL_UTTERANCE_SECONDS = 5.5
WAKEWORD = "ramos"
NOMBRE_ASISTENTE = "Ramos"

# OpenAI client (lee API key desde variable de entorno)
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# -------------------- HELPERS --------------------

def hay_internet(host="8.8.8.8", port=53, timeout=2):
    try:
        socket.setdefaulttimeout(timeout)
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.connect((host, port))
        s.close()
        return True
    except Exception:
        return False


def record_wav_bytes(duration_sec, samplerate=SAMPLE_RATE):
    """Graba audio con sounddevice y devuelve bytes WAV (16-bit mono)."""
    try:
        rec = sd.rec(int(duration_sec * samplerate), samplerate=samplerate, channels=1, dtype='int16')
        sd.wait()
        raw = rec.tobytes()
        bio = io.BytesIO()
        with wave.open(bio, 'wb') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(samplerate)
            wf.writeframes(raw)
        bio.seek(0)
        return bio.read()
    except Exception as e:
        print('record error:', e)
        return b''


def hablar_mac(texto, voz='Monica'):
    # sanitizar comillas para pasar a shell
    texto_safe = texto.replace('"', "'")
    os.system(f'say -v {voz} "{texto_safe}"')

# -------------------- OpenAI wrappers --------------------

def transcribe_with_openai(wav_bytes):
    """Transcribe WAV bytes using OpenAI Whisper (cloud)."""
    if not hay_internet():
        return ""
    try:
        bio = io.BytesIO(wav_bytes)
        bio.name = "input.wav"
        resp = client.audio.transcriptions.create(model="gpt-4o-mini-transcribe", file=bio)
        text = getattr(resp, 'text', None)
        if text is None:
            try:
                text = resp['text']
            except Exception:
                text = ""
        return text or ""
    except Exception as e:
        print('transcribe error:', e)
        return ""


def chat_with_openai(text):
    if not hay_internet():
        return '❌ Sin conexión a Internet.'
    try:
        resp = client.chat.completions.create(
            model='gpt-4o-mini',
            messages=[
                {'role':'system', 'content': f'Eres {NOMBRE_ASISTENTE}, un asistente profesional en español.'},
                {'role':'user', 'content': text}
            ]
        )
        return resp.choices[0].message.content
    except Exception as e:
        print('chat error:', e)
        return '⚠ Error comunicándose con OpenAI.'

# -------------------- Worker QThread --------------------
class WorkerSignals(QObject := type('QObject', (), {})):
    pass

# We'll implement simple QThread workers with signals using dynamic creation to avoid import issues
from PyQt5.QtCore import pyqtSignal, QObject

class Worker(QObject):
    transcribed = pyqtSignal(str)
    replied = pyqtSignal(str)
    tts_done = pyqtSignal()
    error = pyqtSignal(str)

    def __init__(self):
        super().__init__()

    def record_transcribe_chat_tts(self, duration, voice='Monica'):
        try:
            wav = record_wav_bytes(duration)
            if not wav:
                self.error.emit('Error al grabar audio.')
                return
            text = transcribe_with_openai(wav)
            if not text:
                self.error.emit('No se pudo transcribir (posible falta de internet o cuota).')
                return
            self.transcribed.emit(text)
            reply = chat_with_openai(text)
            self.replied.emit(reply)
            # usar say para hablar
            hablar_mac(reply, voz=voice) if 'voz' in locals() or True else hablar_mac(reply)
            self.tts_done.emit()
        except Exception as e:
            self.error.emit(str(e))

# -------------------- GUI PyQt5 --------------------
class RamosApp(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('Ramos Assistant')
        self.setMinimumSize(780, 640)
        self.build_ui()
        self.last_tts = None
        self.worker = Worker()
        # conectar señales
        self.worker.transcribed.connect(self.on_transcribed)
        self.worker.replied.connect(self.on_replied)
        self.worker.error.connect(self.on_error)

    def build_ui(self):
        self.setStyleSheet("""
            QWidget { background: #0f1112; color: #e9eef2; font-family: Arial; }
            QTextEdit { background: #131416; border: 1px solid #222; }
            QLineEdit { background: #131416; border: 1px solid #222; color: #eee; }
            QPushButton { background: #2774ff; color: #fff; border-radius: 6px; padding: 6px; }
            QPushButton.secondary { background: #2b2b2b; color: #ddd; }
            QLabel#title { font-size: 20px; font-weight: bold; }
        """)

        layout = QVBoxLayout()

        top = QHBoxLayout()
        if os.path.exists(LOGO_PATH):
            try:
                pix = QPixmap(LOGO_PATH).scaledToWidth(90, Qt.SmoothTransformation)
                logo = QLabel()
                logo.setPixmap(pix)
                top.addWidget(logo)
            except Exception:
                pass

        title = QLabel('Ramos Assistant')
        title.setObjectName('title')
        top.addWidget(title)
        top.addStretch()
        layout.addLayout(top)

        self.chat = QTextEdit()
        self.chat.setReadOnly(True)
        self.chat.setPlaceholderText('La conversación aparecerá aquí...')
        layout.addWidget(self.chat, stretch=4)

        # input + buttons
        row = QHBoxLayout()
        self.input_line = QLineEdit()
        self.input_line.setPlaceholderText('Escribe o graba...')
        row.addWidget(self.input_line, stretch=3)

        self.btn_send = QPushButton('Enviar')
        self.btn_send.clicked.connect(self.on_send)
        row.addWidget(self.btn_send)

        self.btn_record = QPushButton('🎤 Grabar')
        self.btn_record.clicked.connect(self.on_record)
        row.addWidget(self.btn_record)

        self.btn_play = QPushButton('🔊 Reproducir TTS')
        self.btn_play.clicked.connect(self.on_play_tts)
        row.addWidget(self.btn_play)

        layout.addLayout(row)

        opts = QHBoxLayout()
        self.chk_hotword = QCheckBox('Modo voz continua (hotword)')
        self.chk_hotword.stateChanged.connect(self.toggle_hotword)
        opts.addWidget(self.chk_hotword)
        opts.addStretch()
        self.btn_clear = QPushButton('Limpiar')
        self.btn_clear.clicked.connect(self.on_clear)
        opts.addWidget(self.btn_clear)
        layout.addLayout(opts)

        self.setLayout(layout)

    # ---------------- UI helpers ----------------
    def append_chat(self, who, text):
        ts = time.strftime('%H:%M:%S')
        if who == 'user':
            self.chat.append(f"<b style='color:#7ec8ff'>Tú [{ts}]:</b> {text}")
        else:
            self.chat.append(f"<b style='color:#ffd36b'>{NOMBRE_ASISTENTE} [{ts}]:</b> {text}")

    # ---------------- Actions ----------------
    def on_send(self):
        text = self.input_line.text().strip()
        if not text:
            return
        self.append_chat('user', text)
        self.input_line.clear()
        threading.Thread(target=self._run_worker_record_transcribe_chat, args=(text,), daemon=True).start()

    def _run_worker_record_transcribe_chat(self, text_or_duration):
        # If text_or_duration is a str, we just chat
        if isinstance(text_or_duration, str):
            # chat only
            reply = chat_with_openai(text_or_duration)
            self.append_chat('assistant', reply)
            hablar_mac(reply)
        else:
            # recording flow
            duration = text_or_duration
            # run worker method
            threading.Thread(target=self.worker.record_transcribe_chat_tts, args=(duration,), daemon=True).start()

    def on_record(self):
        self.append_chat('user', '🎤 Grabando...')
        threading.Thread(target=self._run_worker_record_transcribe_chat, args=(FULL_UTTERANCE_SECONDS,), daemon=True).start()

    def on_play_tts(self):
        if hasattr(self, 'last_tts') and self.last_tts:
            threading.Thread(target=hablar_mac, args=(self.last_tts,), daemon=True).start()
        else:
            QMessageBox.information(self, 'Info', 'No hay audio TTS previo.')

    def on_clear(self):
        self.chat.clear()

    # ---------------- Worker signal handlers ----------------
    def on_transcribed(self, text):
        self.append_chat('user', text)

    def on_replied(self, reply):
        self.append_chat('assistant', reply)
        # store last tts text for replay
        self.last_tts = reply

    def on_error(self, msg):
        self.append_chat('assistant', f'⚠ {msg}')

    # ---------------- Hotword (simple) ----------------
    def toggle_hotword(self):
        if self.chk_hotword.isChecked():
            self.stop_event.clear()
            threading.Thread(target=self.hotword_loop, daemon=True).start()
            self.append_chat('assistant', 'Modo voz continua ACTIVADO. Di "ramos"')
        else:
            self.stop_event.set()
            self.append_chat('assistant', 'Modo voz continua DESACTIVADO')

    def hotword_loop(self):
        while not self.stop_event.is_set():
            wav = record_wav_bytes(1.2)
            if not wav:
                time.sleep(0.1)
                continue
            text = transcribe_with_openai(wav).lower()
            if WAKEWORD in text:
                self.append_chat('assistant', 'Wakeword detectada. Escuchando...')
                full = record_wav_bytes(FULL_UTTERANCE_SECONDS)
                utter = transcribe_with_openai(full)
                if utter:
                    self.append_chat('user', utter)
                    reply = chat_with_openai(utter)
                    self.append_chat('assistant', reply)
                    hablar_mac(reply)
            time.sleep(0.2)

# -------------------- app run --------------------

def main():
    app = QApplication(sys.argv)
    win = RamosApp()
    win.show()
    sys.exit(app.exec_())

if __name__ == '__main__':
    main()
