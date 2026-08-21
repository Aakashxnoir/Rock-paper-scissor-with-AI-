import os
import sys
import time
import cv2
import pandas as pd

from id_distance import calc_all_distance
import hand_detection_module

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

num_hand = 1
num_class = 3
num_instance = 500  # per_class
break_time = 2  # min 2 seconds


def generate_data():
    full_data = []
    data_target = 0

    hands = hand_detection_module.HandDetector(max_hands=num_hand)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open camera device 0.")
        sys.exit(1)

    while cap.isOpened():
        success, frame = cap.read()
        if not success or frame is None:
            print("Ignoring empty camera frame.")
            time.sleep(0.05)
            continue

        image, my_list = hands.find_hand_landmarks(
            cv2.flip(frame, 1), draw_landmarks=True
        )
        if my_list:
            height, width, _ = image.shape
            distance_list = calc_all_distance(height, width, my_list)
            full_data.append(distance_list)
            print(len(full_data))

        cv2.imshow("Hands", image)
        key = cv2.waitKey(1)
        if key == ord("q"):
            break

        if len(full_data) >= num_instance:
            print("Creating Pandas DataFrame...")
            hand1_df = pd.DataFrame(full_data)
            hand1_df["y"] = data_target
            hand1_df.to_csv(f"hand-{data_target}.csv", index=False)
            data_target += 1
            full_data = []
            if data_target >= num_class:
                break
            else:
                time.sleep(break_time)
                print("Waiting for 2 seconds, show next gesture")
                time.sleep(break_time)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    generate_data()
