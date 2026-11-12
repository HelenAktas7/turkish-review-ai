from pathlib import Path

import pandas as pd


ANNOTATIONS_PATH = Path("data/annotations/all_annotated_reviews.csv")


def main():
    df = pd.read_csv(ANNOTATIONS_PATH)
    sentiment_names = {0: "olumsuz", 1: "olumlu"}

    print("Konu ve duygu dağılımı:")
    topic_table = pd.crosstab(df["topic"], df["sentiment"])
    print(topic_table.rename(columns=sentiment_names))

    print("\nAciliyet ve duygu dağılımı:")
    urgency_table = pd.crosstab(df["urgency"], df["sentiment"])
    print(urgency_table.rename(columns=sentiment_names))


if __name__ == "__main__":
    main()