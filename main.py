from src.data_generator import generate_data
import subprocess

df = generate_data()
df.to_csv("data/student_data.csv", index=False)

print("Data generated")

subprocess.run(["python", "src/train_model.py"])
subprocess.run(["python", "src/predict.py"])