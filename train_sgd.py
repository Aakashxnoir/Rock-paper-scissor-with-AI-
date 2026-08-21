import os
import sys
import pickle
import pandas as pd
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

from data_generation import num_class

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def train_model():
    dfs = []
    for i in range(num_class):
        hand_new = pd.read_csv(f'hand-{i}.csv')
        dfs.append(hand_new)
    hand_df = pd.concat(dfs, ignore_index=True)
    hand_df = hand_df.sample(frac=1, random_state=42)

    x, y = hand_df.drop('y', axis=1), hand_df['y']

    feature_names = [f'feature{i}' for i in range(x.shape[1])]
    x.columns = feature_names

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, random_state=14, test_size=0.5
    )

    sgd_clf = SGDClassifier(random_state=20)
    sgd_clf.fit(x_train, y_train)
    pickle.dump(sgd_clf, open('hand_model.sav', 'wb'))

    y_pred = sgd_clf.predict(x_test)
    acc_score = accuracy_score(y_test, y_pred)
    print('Model Accuracy : ', acc_score)


if __name__ == '__main__':
    train_model()
