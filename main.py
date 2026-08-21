import os
import sys
import time
import pickle
import warnings
from random import choice
from collections import deque

import cv2
import numpy as np
import pandas as pd

import hand_detection_module
from data_generation import num_hand
from id_distance import calc_all_distance

# Ignore third-party deprecation warnings (e.g., protobuf / sklearn warnings)
warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Single persistent window name for the entire application lifetime
MAIN_WINDOW = "Rock Paper Scissors"

model_name = 'hand_model.sav'
font = cv2.FONT_HERSHEY_SIMPLEX
hands = hand_detection_module.HandDetector(max_hands=num_hand)
model = pickle.load(open(model_name, 'rb'))
TIMER = int(3)
cScore = int(0)
uScore = int(0)
smooth_factor = 10


def rps(num):
    if num == 0:
        return 'PAPER'
    elif num == 1:
        return 'ROCK'
    else:
        return 'SCISSOR'


def findout_winner(user_move, computer_move):
    winning_combinations = {
        'ROCK': 'SCISSOR',
        'PAPER': 'ROCK',
        'SCISSOR': 'PAPER',
    }
    if user_move == computer_move:
        return "It's a tie!"
    elif winning_combinations[user_move] == computer_move:
        return "You won!"
    else:
        return "Computer won"


def display_computer_move(computer_move_name, image):
    icon = cv2.imread(
        f"images/{computer_move_name}.png", cv2.IMREAD_UNCHANGED
    )
    if icon is None:
        return image
    icon = cv2.resize(icon, (300, 140))

    roi = image[200:340, 50:350]

    if icon.shape[2] == 4:
        mask = icon[:, :, 3]
        icon_bgr = icon[:, :, :3]
    else:
        mask = cv2.cvtColor(icon, cv2.COLOR_BGR2GRAY)
        icon_bgr = icon

    mask = cv2.threshold(mask, 1, 255, cv2.THRESH_BINARY)[1]

    img1_bg = cv2.bitwise_and(roi, roi, mask=cv2.bitwise_not(mask))
    img2_fg = cv2.bitwise_and(icon_bgr, icon_bgr, mask=mask)
    combined = cv2.add(img1_bg, img2_fg)
    image[200:340, 50:350] = combined

    return image


def show_winner(user_score, computer_score):
    if user_score > computer_score:
        image = cv2.imread("images/youwin.jpg")
    elif user_score < computer_score:
        image = cv2.imread("images/comwins.png")
    else:
        image = cv2.imread("images/draw.png")

    if image is not None:
        image = cv2.resize(image, (1280, 720))
        cv2.rectangle(image, (0, 630), (1280, 720), (0, 0, 0), -1)
        cv2.putText(
            image,
            "MATCH OVER! PRESS ANY KEY TO PLAY AGAIN OR ESC TO QUIT",
            (80, 685),
            font,
            1.1,
            (0, 255, 255),
            3,
            cv2.LINE_AA,
        )
        cv2.imshow(MAIN_WINDOW, image)

    key = cv2.waitKey(0)
    return key != 27  # Return False if ESC is pressed


def get_camera():
    for index in [0, 1, 2, -1]:
        cap = cv2.VideoCapture(index)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            ret, frame = cap.read()
            if ret and frame is not None:
                return cap
            cap.release()
    return None


def play_game():
    global TIMER, cScore, uScore
    de = deque(['nothing'] * smooth_factor, maxlen=smooth_factor)

    cap = get_camera()
    if cap is None:
        print("\nERROR: No accessible camera device found.")
        err_frame = np.zeros((480, 850, 3), dtype=np.uint8)
        cv2.putText(
            err_frame,
            "No Webcam Detected!",
            (200, 200),
            font,
            1.2,
            (0, 0, 255),
            3,
        )
        cv2.putText(
            err_frame,
            "Please connect a camera and try again.",
            (120, 280),
            font,
            0.9,
            (255, 255, 255),
            2,
        )
        cv2.namedWindow(MAIN_WINDOW, cv2.WINDOW_NORMAL)
        cv2.imshow(MAIN_WINDOW, err_frame)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        return

    # Create a single persistent window once
    cv2.namedWindow(MAIN_WINDOW, cv2.WINDOW_NORMAL)

    feature_names = [f'feature{i}' for i in range(210)]
    while True:
        ret, raw_frame = cap.read()
        if not ret or raw_frame is None:
            time.sleep(0.05)
            continue

        frame = cv2.resize(raw_frame, (1280, 720))
        frame = cv2.flip(frame, 1)

        # Top Banner
        cv2.rectangle(frame, (0, 0), (1280, 60), (0, 0, 0), -1)
        cv2.putText(
            frame,
            "ROCK PAPER SCISSORS GAME",
            (380, 42),
            font,
            1.2,
            (0, 255, 255),
            3,
            cv2.LINE_AA,
        )

        # Bottom Instructions Banner
        cv2.rectangle(frame, (0, 630), (1280, 720), (0, 0, 0), -1)
        cv2.putText(
            frame,
            "PRESS KEYS 1 TO 9 ON KEYBOARD TO SELECT ROUNDS & START",
            (60, 685),
            font,
            1.1,
            (0, 255, 255),
            3,
            cv2.LINE_AA,
        )

        cv2.imshow(MAIN_WINDOW, frame)
        r = cv2.waitKey(25)

        # Handle quitting from start screen
        if r == 27 or r == ord('q'):
            break

        while 48 < r <= 57:
            prev = time.time()
            TIMER = 3

            while TIMER >= 0:
                ret, raw_img = cap.read()
                if not ret or raw_img is None:
                    time.sleep(0.05)
                    continue
                img = cv2.resize(raw_img, (1280, 720))
                img = cv2.flip(img, 1)

                cv2.rectangle(img, (140, 490), (1140, 580), (0, 0, 0), -1)
                cv2.putText(
                    img,
                    f"Show your move in: {TIMER}",
                    (200, 555),
                    font,
                    2,
                    (0, 255, 255),
                    3,
                    cv2.LINE_AA,
                )
                cv2.imshow(MAIN_WINDOW, img)
                cv2.waitKey(25)

                cur = time.time()
                if cur - prev >= 1:
                    prev = cur
                    TIMER -= 1

            else:
                i = 0
                image = cv2.resize(raw_frame, (1280, 720))
                while i < smooth_factor:
                    success, move_raw = cap.read()
                    if not success or move_raw is None:
                        time.sleep(0.05)
                        continue
                    move_img = cv2.resize(move_raw, (1280, 720))
                    move_img = cv2.flip(move_img, 1)
                    image, list_of_landmarks = hands.find_hand_landmarks(
                        move_img, draw_landmarks=True
                    )
                    height, width, _ = image.shape
                    all_distance = calc_all_distance(
                        height, width, list_of_landmarks
                    )
                    all_distance_df = pd.DataFrame(
                        [all_distance], columns=feature_names
                    )

                    prediction = rps(model.predict(all_distance_df)[0])
                    de.appendleft(prediction)
                    i += 1

                de_list = list(de)
                de_df = pd.DataFrame(de_list, columns=['prediction'])
                mode_of_prediction = de_df['prediction'].mode()[0]

                cv2.rectangle(image, (0, 0), (1280, 50), (0, 0, 0), -1)
                image = cv2.putText(
                    image,
                    f"Your move: {mode_of_prediction}",
                    (700, 38),
                    font,
                    1,
                    (0, 255, 0),
                    3,
                )

                user_move = mode_of_prediction
                computer_move = choice(['ROCK', 'PAPER', 'SCISSOR'])

                winner = findout_winner(user_move, computer_move)
                image = cv2.putText(
                    image,
                    f"Computer's move: {computer_move}",
                    (20, 38),
                    font,
                    1,
                    (0, 255, 0),
                    3,
                )

                # Bottom result area
                cv2.rectangle(image, (0, 550), (1280, 720), (0, 0, 0), -1)
                image = cv2.putText(
                    image,
                    f"Result: {winner}",
                    (450, 600),
                    font,
                    1.5,
                    (0, 255, 0),
                    3,
                )
                if winner == "You won!":
                    uScore += 1
                elif winner == "Computer won":
                    cScore += 1

                image = cv2.putText(
                    image,
                    f"Your Score: {uScore}",
                    (800, 650),
                    font,
                    1,
                    (0, 255, 0),
                    3,
                )
                image = cv2.putText(
                    image,
                    f"Computer's Score: {cScore}",
                    (100, 650),
                    font,
                    1,
                    (0, 255, 0),
                    3,
                )
                image = cv2.putText(
                    image,
                    "PRESS ANY KEY (OR WAIT 3s) FOR NEXT ROUND",
                    (100, 700),
                    font,
                    0.9,
                    (0, 255, 255),
                    2,
                )
                display_computer_move(computer_move, image)

                r -= 1
                print(f"Rounds remaining in match: {r - 48}")
                cv2.imshow(MAIN_WINDOW, image)

                # Auto-advance after 3 seconds or immediately on any keypress
                key_pressed = cv2.waitKey(3000)

                if key_pressed == 27:  # ESC key pressed
                    break

                if r == 48:
                    play_again = show_winner(uScore, cScore)
                    uScore, cScore = 0, 0
                    if not play_again:
                        cap.release()
                        cv2.destroyAllWindows()
                        return

            TIMER = 3

    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    play_game()
