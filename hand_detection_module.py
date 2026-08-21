import cv2
import mediapipe.python.solutions.hands as mp_hands  # type: ignore
import mediapipe.python.solutions.drawing_utils as mp_drawing  # type: ignore


class HandDetector:
    def __init__(
        self,
        mode: bool = False,
        max_hands: int = 2,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ):
        self.mode = mode
        self.max_hands = max_hands
        self.dict_confidence = min_detection_confidence
        self.track_confidence = min_tracking_confidence

        self.mp_hands = mp_hands
        self.hands = mp_hands.Hands(
            static_image_mode=mode,
            max_num_hands=max_hands,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )  # type: ignore
        self.mp_drawing = mp_drawing

    def find_hand_landmarks(self, image, draw_landmarks=True):
        landmark_list = []

        try:
            img = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            img.flags.writeable = False
            results = self.hands.process(img)  # type: ignore
            img.flags.writeable = True
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

            hl_list = getattr(results, 'multi_hand_landmarks', None)
            if hl_list:
                for hand_landmarks in hl_list:
                    if draw_landmarks:
                        self.mp_drawing.draw_landmarks(
                            img,
                            hand_landmarks,
                            list(self.mp_hands.HAND_CONNECTIONS),
                        )
                    for i in range(21):
                        per_point = [
                            hand_landmarks.landmark[i].x,
                            hand_landmarks.landmark[i].y,
                            hand_landmarks.landmark[i].z,
                        ]
                        landmark_list.append(per_point)
        except Exception as e:
            print(f"Error processing hand landmarks: {e}")
            return image, []

        return img, landmark_list
