import sounddevice as sd
from scipy.io.wavfile import write

import librosa
import numpy as np

import json
import os

from sklearn.metrics.pairwise import cosine_similarity


DATABASE = "eridian_memory.json"


# --------------------------
# Memory
# --------------------------

if os.path.exists(DATABASE):
    with open(DATABASE) as f:
        memory = json.load(f)

else:
    memory = []


def save():
    with open(DATABASE, "w") as f:
        json.dump(memory, f, indent=4)



# --------------------------
# Record alien speech
# --------------------------

def record():

    seconds = int(input("Seconds: "))

    rate = 44100

    print("Recording...")

    audio = sd.rec(
        seconds * rate,
        samplerate=rate,
        channels=1
    )

    sd.wait()

    write(
        "alien.wav",
        rate,
        audio
    )

    print("Saved alien.wav")



# --------------------------
# Convert sound into pattern
# --------------------------

def analyze(filename):

    y, sr = librosa.load(
        filename,
        sr=None
    )


    # frequency spectrum
    spectrum = librosa.feature.mfcc(
        y=y,
        sr=sr,
        n_mfcc=20
    )


    # average into fingerprint
    fingerprint = np.mean(
        spectrum,
        axis=1
    )


    return fingerprint.tolist()



# --------------------------
# Teach word
# --------------------------

def teach():

    sound = analyze(
        "alien.wav"
    )


    meaning = input(
        "Meaning: "
    )


    memory.append(
        {
            "sound": sound,
            "meaning": meaning
        }
    )


    save()

    print(
        "Learned:",
        meaning
    )



# --------------------------
# Translate
# --------------------------

def translate():

    current = np.array(
        analyze("alien.wav")
    ).reshape(1,-1)



    best = None
    score = 0


    for word in memory:

        stored = np.array(
            word["sound"]
        ).reshape(1,-1)


        similarity = cosine_similarity(
            current,
            stored
        )[0][0]


        if similarity > score:

            score = similarity
            best = word



    if best and score > 0.85:

        print(
            "Translation:",
            best["meaning"]
        )

        print(
            "Confidence:",
            round(score*100,2),
            "%"
        )


    else:

        print(
            "Unknown phrase"
        )



# --------------------------
# Main loop
# --------------------------

while True:


    print("""
1. Record
2. Teach
3. Translate
4. Memory
5. Exit
""")


    choice = input("> ")


    if choice == "1":

        record()


    elif choice == "2":

        teach()


    elif choice == "3":

        translate()


    elif choice == "4":

        for x in memory:
            print(
                x["meaning"]
            )


    elif choice == "5":

        break