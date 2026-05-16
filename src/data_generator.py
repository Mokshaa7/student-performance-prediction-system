import pandas as pd
import numpy as np

np.random.seed(42)

def generate_data(n=500):
    data = {
        "study_hours": np.random.uniform(1, 10, n),
        "attendance": np.random.uniform(50, 100, n),
        "previous_marks": np.random.uniform(40, 100, n),
        "sleep_hours": np.random.uniform(4, 10, n),
        "extracurricular": np.random.randint(0, 2, n)
    }

    df = pd.DataFrame(data)

    df["final_score"] = (
        df["study_hours"] * 5 +
        df["attendance"] * 0.3 +
        df["previous_marks"] * 0.4 +
        df["sleep_hours"] * 2 +
        df["extracurricular"] * 3 +
        np.random.normal(0, 5, n)
    )

    return df

if __name__ == "__main__":
    df = generate_data()
    df.to_csv("data/student_data.csv", index=False)