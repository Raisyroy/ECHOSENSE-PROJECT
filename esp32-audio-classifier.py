#!/usr/bin/env python
# coding: utf-8

import time
import threading
import numpy as np
import speech_recognition as sr
import requests
import serial

from tflite_support.task import audio
from tflite_support.task import core
from tflite_support.task import processor

# ===================== CONFIG =====================
MODEL_PATH = "soundclassifier_with_metadata.tflite"
MAX_RESULTS = 5
SCORE_THRESHOLD = 0.0
OVERLAPPING_FACTOR = 0.5
NUM_THREADS = 4
ENABLE_EDGETPU = False
THRESHOLD = 97.0

THINGSPEAK_API_KEY = "UYABM3PN38X703T8"
THINGSPEAK_CHANNEL_ID = "3230839"
THINGSPEAK_API_ENDPOINT = (
    f"https://api.thingspeak.com/channels/{THINGSPEAK_CHANNEL_ID}/feeds.json"
)

SERIAL_PORT = "/dev/ttyUSB0"          #  CHANGE THIS
BAUD_RATE = 9600
# =================================================
#----- Validation --------
if not (0 < OVERLAPPING_FACTOR < 1):
    raise ValueError("Overlapping factor must be between 0 and 1")

if not (0.0 <= SCORE_THRESHOLD <= 1.0):
    raise ValueError("Score threshold must be between 0 and 1")
# ==================================================


# ================= SERIAL SETUP ==================
try:
    esp32 = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
    time.sleep(2)
    print(" ESP32 Connected")
except:
    esp32 = None
    print(" ESP32 Not Connected")

# ================= SHARED STATE ==================
latest_name = None
latest_speech = None
last_command_sent = None
lock = threading.Lock()

# ================= SERIAL SEND ===================
def send_to_esp32(value):
    global last_command_sent
    if esp32 and last_command_sent != value:
        esp32.write(f"{value}\n".encode())
        last_command_sent = value
        print(f" Sent {value} to ESP32")

# ========== SOUND CLASSIFIER THREAD ==========
def sound_detection():
    base_options = core.BaseOptions(
    file_name=MODEL_PATH,
    use_coral=ENABLE_EDGETPU,
    num_threads=NUM_THREADS
)

    classification_options = processor.ClassificationOptions(
        max_results=MAX_RESULTS,
        score_threshold=SCORE_THRESHOLD
    )

    options = audio.AudioClassifierOptions(
        base_options=base_options,
        classification_options=classification_options
    )

    classifier = audio.AudioClassifier.create_from_options(options)

    # -------- Audio Setup --------
    audio_record = classifier.create_audio_record()
    tensor_audio = classifier.create_input_tensor_audio()

    input_length_sec = len(tensor_audio.buffer) / tensor_audio.format.sample_rate
    interval_between_inference = input_length_sec * (1 - OVERLAPPING_FACTOR)
    pause_time = interval_between_inference * 0.1

    print(f"Input window: {input_length_sec:.2f}s")
    print(f"Inference interval: {interval_between_inference:.2f}s")

    # -------- Start Recording --------
    audio_record.start_recording()

    print(" Listening... Press Ctrl+C to stop\n")

    last_inference_time = time.time()

    # -------- Inference Loop --------
    try:
        while True:
            now = time.time()
            if now - last_inference_time < interval_between_inference:
                time.sleep(pause_time)
                continue

            last_inference_time = now

            tensor_audio.load_from_audio_record(audio_record)
            result = classifier.classify(tensor_audio)

            # Print detected sounds
            if result.classifications:
                classes = result.classifications[0].classes

                # filter out NaN scores
                valid_classes = [c for c in classes if not np.isnan(c.score)]

                if valid_classes:
                    best = max(valid_classes, key=lambda c: c.score)
                    score_pct = best.score * 100
                    sound = best.class_name.lower()
                    if score_pct > THRESHOLD:
                        print(f"Detected: {best.class_name} | {score_pct:.1f}%")
                        if "horn" in sound:
                            send_to_esp32(2)

                        elif "ambulance" in sound:
                            send_to_esp32(3)
                   
                else:
                    print("No valid sound detected")

                print("-" * 40)
            time.sleep(0.1)

    except KeyboardInterrupt:
        print("\n Audio classification stopped.")

# ========== SPEECH RECOGNITION THREAD ==========
def speech_recognition_thread():
    global latest_speech
    recognizer = sr.Recognizer()
    mic = sr.Microphone()

    print(" Speech recognition started")

    while True:
        with mic as source:
            recognizer.adjust_for_ambient_noise(source, duration=0.5)
            try:
                audio_data = recognizer.listen(source, phrase_time_limit=4)
                text = recognizer.recognize_google(audio_data).lower()
                with lock:
                    latest_speech = text
                print(f" You said: {text}")
            except sr.UnknownValueError:
                pass
            except sr.RequestError as e:
                print(f"API Error: {e}")
            except Exception as e:
                print(f"Mic Error: {e}")

# ========== THINGSPEAK THREAD ==========
def thingspeak_thread():
    global latest_name
    while True:
        try:
            response = requests.get(
                THINGSPEAK_API_ENDPOINT,
                params={"api_key": THINGSPEAK_API_KEY, "results": 1},
                timeout=5,
            )
            data = response.json()

            if "feeds" in data and data["feeds"]:
                name = data["feeds"][0].get("field1")
                with lock:
                    latest_name = name
                print(f" ThingSpeak Name: {name}")

        except Exception as e:
            print("ThingSpeak Error:", e)

        time.sleep(15)

# ========== DECISION THREAD ==========
def decision_thread():
    while True:
        with lock:
            name = latest_name
            speech = latest_speech

        if name and speech and name.lower() in speech:
            send_to_esp32(1)

        time.sleep(1)

# ================= START THREADS =================
if __name__ == "__main__":
    t1 = threading.Thread(target=sound_detection, daemon=True)
    t2 = threading.Thread(target=speech_recognition_thread, daemon=True)
    t3 = threading.Thread(target=thingspeak_thread, daemon=True)
    t4 = threading.Thread(target=decision_thread, daemon=True)

    t1.start()
    t2.start()
    t3.start()
    t4.start()

    print(" System running (Ctrl+C to stop)")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print(" Stopping system...")
