
# Smart Recorder
# Codingal AI Expert - Module 6 Lesson 2
# Records only when someone is speaking and removes silence.

import os
import sys
import time
import queue
import threading
import collections
import urllib.request
import zipfile

import cv2
import numpy as np
import onnxruntime
import soundfile as sf
import sounddevice as sd


# --------------------------------------------------
# 1. Download AI Model
# --------------------------------------------------

MODEL_URL = "https://codingal.s3.ap-south-1.amazonaws.com/media/blackops/lesson-plan-assets/M6_model_silero_vad-3183.zip"

HERE = os.path.dirname(os.path.abspath(__file__))

MODEL_DIR = os.path.join(HERE, "models")
MODEL = os.path.join(
    MODEL_DIR, "silero_vad", "silero_vad.onnx"
)

if not os.path.exists(MODEL):

    print("Downloading AI speech detection model...")

    os.makedirs(MODEL_DIR, exist_ok=True)

    zip_path, _ = urllib.request.urlretrieve(MODEL_URL)

    with zipfile.ZipFile(zip_path, "r") as zip_file:
        zip_file.extractall(MODEL_DIR)

    print("Model downloaded successfully!")


# --------------------------------------------------
# 2. Audio Settings
# --------------------------------------------------

RATE = 16000
FRAME = 512

START = 0.5
STOP = 0.35
HOLD = 6

FILE = None

if "--file" in sys.argv:
    FILE = sys.argv[sys.argv.index("--file") + 1]

TEST = "--test" in sys.argv


# --------------------------------------------------
# 3. Load AI Model
# --------------------------------------------------

options = onnxruntime.SessionOptions()
options.intra_op_num_threads = 1

vad = onnxruntime.InferenceSession(MODEL, options)


# --------------------------------------------------
# 4. Recorder State
# --------------------------------------------------

state = {
    "memory": np.zeros((2, 1, 128), dtype=np.float32),
    "before": np.zeros(64, dtype=np.float32),
    "speaking": False,
    "hold": 0,
    "kept": [],
    "pieces": 0,
    "frames": 0,
    "chances": collections.deque(
        [0.0] * 150, maxlen=150
    ),
    "saved": "",
    "running": True
}


# --------------------------------------------------
# 5. Read Audio
# --------------------------------------------------

def sounds(path):

    if path:

        audio, rate = sf.read(
            path,
            dtype="float32",
            always_2d=True
        )

        # Convert stereo to mono
        audio = audio.mean(axis=1)

        # Convert audio to 16000 Hz
        if rate != RATE:

            new_length = int(
                len(audio) * RATE / rate
            )

            audio = np.interp(
                np.arange(new_length) * rate / RATE,
                np.arange(len(audio)),
                audio
            ).astype(np.float32)

        for i in range(0, len(audio) - FRAME + 1, FRAME):

            yield audio[i:i + FRAME]

            time.sleep(0 if TEST else FRAME / RATE)

        return

    # Microphone recording

    heard = queue.Queue()

    def callback(indata, frames, time_info, status):

        if status:
            print("Audio status:", status)

        heard.put(indata[:, 0].copy())

    with sd.InputStream(
        samplerate=RATE,
        channels=1,
        blocksize=FRAME,
        callback=callback
    ):

        while state["running"]:
            yield heard.get()


# --------------------------------------------------
# 6. AI Speech Detection
# --------------------------------------------------

def speech_chance(frame):

    x = np.concatenate([
        state["before"],
        frame
    ])[None, :]

    state["before"] = frame[-64:]

    chance, state["memory"] = vad.run(
        None,
        {
            "input": x,
            "state": state["memory"],
            "sr": np.array(RATE, dtype=np.int64)
        }
    )

    return float(chance[0][0])


# --------------------------------------------------
# 7. Decide Whether Someone Is Speaking
# --------------------------------------------------

def decide(chance, was_speaking):

    voice = (
        chance > START
        or (was_speaking and chance > STOP)
    )

    if voice:
        state["hold"] = HOLD
    else:
        state["hold"] = max(
            0, state["hold"] - 1
        )

    return state["hold"] > 0


# --------------------------------------------------
# 8. Listen and Keep Speech
# --------------------------------------------------

def listen():

    just_before = collections.deque(
        maxlen=HOLD
    )

    try:

        for frame in sounds(FILE):

            was_speaking = state["speaking"]

            chance = speech_chance(frame)

            state["speaking"] = decide(
                chance,
                was_speaking
            )

            if state["speaking"]:

                if not was_speaking:
                    state["pieces"] += 1

                    state["kept"].extend(
                        list(just_before)
                    )

                state["kept"].append(frame)

            just_before.append(frame)

            state["chances"].append(chance)

            state["frames"] += 1

            if TEST and state["frames"] % 16 == 0:

                print(
                    "%5.1f s  chance %.2f  %-9s  kept %4.1f s"
                    % (
                        state["frames"] * FRAME / RATE,
                        chance,
                        "RECORDING" if state["speaking"] else "waiting",
                        len(state["kept"]) * FRAME / RATE
                    )
                )

    except Exception as e:

        print("Recording error:", e)

    finally:
        state["running"] = False


# --------------------------------------------------
# 9. Save Recording and Show Report
# --------------------------------------------------

def report(write=False):

    if write and state["kept"]:

        output = np.concatenate(state["kept"])

        output_path = os.path.join(
            HERE,
            "smart_recording.wav"
        )

        sf.write(
            output_path,
            output,
            RATE
        )

        state["saved"] = "Saved smart_recording.wav"

    listened = state["frames"] * FRAME / RATE

    kept = len(state["kept"]) * FRAME / RATE

    removed = max(0, listened - kept)

    return (
        "Listened %.1f s   kept %.1f s in %d pieces   removed %.1f s of silence"
        % (
            listened,
            kept,
            state["pieces"],
            removed
        )
    )


# --------------------------------------------------
# 10. Test Mode
# --------------------------------------------------

if TEST:

    listen()

    print(report(write=True), state["saved"])

    sys.exit()


# --------------------------------------------------
# 11. Start Background Recording
# --------------------------------------------------

worker = threading.Thread(
    target=listen,
    daemon=True
)

worker.start()


# --------------------------------------------------
# 12. Open Smart Recorder Window
# --------------------------------------------------

FONT = cv2.FONT_HERSHEY_SIMPLEX

WHITE = (255, 255, 255)

try:

    while state["running"]:

        view = np.full(
            (420, 760, 3),
            30,
            dtype=np.uint8
        )

        # Recording indicator

        cv2.circle(
            view,
            (55, 100),
            28,
            (40, 40, 220) if state["speaking"]
            else (90, 90, 90),
            -1
        )

        cv2.putText(
            view,
            "Recording..." if state["speaking"]
            else "Waiting for a voice",
            (100, 112),
            FONT,
            1.0,
            WHITE,
            2
        )

        # Speech threshold lines

        for level, colour in (
            (START, (60, 60, 230)),
            (STOP, (0, 165, 255))
        ):

            cv2.line(
                view,
                (20, 320 - int(160 * level)),
                (740, 320 - int(160 * level)),
                colour,
                1
            )

        # Speech probability graph

        points = np.array(
            [
                (
                    20 + i * 720 // 150,
                    320 - int(160 * c)
                )
                for i, c in enumerate(state["chances"])
            ],
            dtype=np.int32
        )

        cv2.polylines(
            view,
            [points],
            False,
            (0, 220, 0),
            2
        )

        # Instructions

        cv2.putText(
            view,
            "Speech chance - last 4.8 seconds",
            (20, 150),
            FONT,
            0.5,
            WHITE,
            1
        )

        cv2.putText(
            view,
            "Press S to save | Q to quit",
            (20, 180),
            FONT,
            0.6,
            WHITE,
            1
        )

        # Recording report

        cv2.putText(
            view,
            report(),
            (20, 365),
            FONT,
            0.55,
            WHITE,
            1
        )

        cv2.putText(
            view,
            state["saved"],
            (20, 400),
            FONT,
            0.6,
            (0, 255, 255),
            1
        )

        cv2.imshow(
            "Smart Recorder",
            view
        )

        key = cv2.waitKey(33) & 255

        if key == ord("s"):

            print(report(write=True))

        if key in (ord("q"), 27):

            break

        if cv2.getWindowProperty(
            "Smart Recorder",
            cv2.WND_PROP_VISIBLE
        ) < 1:

            break

finally:

    state["running"] = False

    worker.join(timeout=3)

    print(report(write=True), state["saved"])

    cv2.destroyAllWindows()
