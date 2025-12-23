# main.py - Multilingual Voice Agent 'Anne' (English & Hindi)
# English: Streaming Edge-TTS (natural + fast start)
# Hindi: gTTS (reliable, good quality)
# Reliable playback strategy: Edge uses PyAudio streaming, gTTS uses pygame (proven stable)

import os
import sys
import numpy as np
import sounddevice as sd
from queue import Queue
import json
import time
import asyncio
import edge_tts
import pyaudio
import pygame
from io import BytesIO

from vosk import Model, KaldiRecognizer

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_ollama import OllamaLLM

from gtts import gTTS

# ============================
# Config
# ============================
RECORD_SAMPLE_RATE = 16000

EN_MODEL_PATH = "model/vosk-model-small-en-us-0.15"
HI_MODEL_PATH = "model/vosk-model-small-hi-0.22"

# Faster model for quicker responses
OLLAMA_MODEL = "qwen2.5:3b"          # Fast + multilingual support

# Edge-TTS for English only (super natural + streaming)
EN_VOICE = "en-US-AriaNeural"
EN_RATE = "+10%"                     # Lively pace

# Global language
selected_lang = "1"  # 1=English, 2=Hindi

# ============================
# Load Vosk Models
# ============================
print("Loading Vosk English model...")
en_vosk_model = Model(EN_MODEL_PATH)
print("English Vosk loaded.")

print("Loading Vosk Hindi model...")
hi_vosk_model = Model(HI_MODEL_PATH)
print("Hindi Vosk loaded.")

# ============================
# Connect to Ollama + Preload
# ============================
print("Connecting to Ollama...")
llm = OllamaLLM(model=OLLAMA_MODEL)
print("Preloading model for faster responses...")
llm.invoke("Hi")  # Warm-up
print("Ollama ready!\n")

# ============================
# Audio Setup
# ============================
p = pyaudio.PyAudio()                                 # For Edge-TTS streaming (English)
pygame.mixer.init(frequency=24000, size=-16, channels=1, buffer=1024)  # For gTTS (Hindi) + fallback

# ============================
# Chat Memory & Prompt
# ============================
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are Anne, a warm, friendly, and natural voice assistant. "
               "Respond concisely and naturally. "
               "Match the user's language: reply in English if they speak English, "
               "in Hindi if they speak Hindi (use Devanagari script)."),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{input}")
])

chat_history = InMemoryChatMessageHistory()

chain_with_history = RunnableWithMessageHistory(
    prompt | llm,
    lambda _: chat_history,
    input_messages_key="input",
    history_messages_key="history",
)

# ============================
# Language Selection
# ============================
print("Select language for Anne:")
print("1 - English")
print("2 - Hindi\n")

while True:
    choice = input("Enter 1 or 2: ").strip()
    if choice in ["1", "2"]:
        selected_lang = choice
        lang_names = {"1": "English", "2": "Hindi"}
        print(f"\nLanguage set to {lang_names[choice]}.\n")
        break
    else:
        print("Invalid choice. Please enter 1 or 2.")

# ============================
# TTS: speak() - Efficient & Reliable Strategy
# ============================
def speak(text: str):
    print(f"\nAnne: {text}\n")
    
    if not text.strip():
        return
    
    try:
        if selected_lang == "1":  # English → Edge-TTS streaming to pygame (clear + fast start)
            communicate = edge_tts.Communicate(text, EN_VOICE, rate=EN_RATE)
            
            # Collect all audio chunks into memory (streaming still starts fast)
            audio_data = BytesIO()
            for chunk in communicate.stream_sync():
                if chunk["type"] == "audio":
                    audio_data.write(chunk["data"])
            
            audio_data.seek(0)
            
            print("🔊 Speaking (English - streaming via pygame)...\n")
            pygame.mixer.music.load(audio_data, 'mp3')  # Edge-TTS chunks are MP3-encoded internally
            pygame.mixer.music.play()
            
            while pygame.mixer.music.get_busy():
                pygame.time.Clock().tick(10)
                
        else:  # Hindi → gTTS + pygame (unchanged, reliable)
            tts = gTTS(text=text, lang="hi", slow=False)
            fp = BytesIO()
            tts.write_to_fp(fp)
            fp.seek(0)
            
            print("🔊 Speaking (Hindi)...\n")
            pygame.mixer.music.load(fp, 'mp3')
            pygame.mixer.music.play()
            
            while pygame.mixer.music.get_busy():
                pygame.time.Clock().tick(10)
                
    except Exception as e:
        print(f"TTS error: {e}")
        # Fallback remains the same
        fallback_text = "Sorry, I couldn't speak that."
        print(fallback_text)
        try:
            fallback_tts = gTTS(text=fallback_text, lang="en", slow=False)
            fallback_fp = BytesIO()
            fallback_tts.write_to_fp(fallback_fp)
            fallback_fp.seek(0)
            pygame.mixer.music.load(fallback_fp, 'mp3')
            pygame.mixer.music.play()
            while pygame.mixer.music.get_busy():
                pygame.time.Clock().tick(10)
        except:
            pass
# ============================
# STT: record_audio()
# ============================
def record_audio():
    print("🎤 Recording... Speak now!")
    print("   Press Enter when finished.\n")

    q = Queue()

    def callback(indata, frames, time_info, status):
        q.put(bytes(indata))

    stream = sd.RawInputStream(
        samplerate=RECORD_SAMPLE_RATE,
        channels=1,
        dtype='int16',
        callback=callback
    )
    stream.start()

    current_model = en_vosk_model if selected_lang == "1" else hi_vosk_model
    recognizer = KaldiRecognizer(current_model, RECORD_SAMPLE_RATE)

    try:
        input()  # Wait for Enter
        print("Processing speech...")
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        stream.stop()
        stream.close()

    full_text = ""
    while not q.empty():
        data = q.get()
        if recognizer.AcceptWaveform(data):
            result = json.loads(recognizer.Result())
            full_text += " " + result.get("text", "")

    final = json.loads(recognizer.FinalResult())
    full_text += " " + final.get("text", "")

    return full_text.strip()

# ============================
# Main Loop
# ============================
print("🚀 Voice Agent 'Anne' is ready!")
print("• English: Super natural voice with instant start")
print("• Hindi: Reliable and clear gTTS voice")
print("• Press Enter when done speaking")
print("• Say 'exit', 'quit', 'bye', 'goodbye', 'alvida', or 'namaste' to end\n")

try:
    while True:
        user_text = record_audio()

        if not user_text:
            speak("I didn't hear anything. Please try again.")
            continue

        print(f"You: {user_text}\n")

        if user_text.lower() in ["exit", "quit", "bye", "goodbye", "alvida", "namaste", "band karo"]:
            speak("Goodbye! Take care.")
            break

        response = chain_with_history.invoke(
            {"input": user_text},
            config={"configurable": {"session_id": "default"}}
        )

        chat_history.add_user_message(user_text)
        chat_history.add_ai_message(response)

        speak(response)

except KeyboardInterrupt:
    print("\nGoodbye!")
finally:
    p.terminate()