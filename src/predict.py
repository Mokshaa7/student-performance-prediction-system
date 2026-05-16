import pickle
import numpy as np
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

with open("models/model.pkl", "rb") as f:
    model = pickle.load(f)

sample = np.array([[5, 80, 70, 7, 1]])
prediction = model.predict(sample)

# Save prediction to output
prediction_data = {
    "sample_input": sample.tolist()[0],
    "predicted_score": float(prediction[0]),
    "features": ["study_hours", "attendance", "previous_marks", "sleep_hours", "extracurricular"]
}

with open("output/prediction_result.json", "w") as f:
    json.dump(prediction_data, f, indent=2)

# Visualization: Sample Input Features
feature_names = ["Study\nHours", "Attendance\n(%)", "Previous\nMarks", "Sleep\nHours", "Extra-\ncurricular"]
feature_values = sample[0]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Bar plot of input features
colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A', '#98D8C8']
ax1.bar(feature_names, feature_values, color=colors, edgecolor='black', linewidth=1.5)
ax1.set_ylabel('Value', fontsize=12)
ax1.set_title('Input Features for Prediction', fontsize=14, fontweight='bold')
ax1.grid(True, alpha=0.3, axis='y')
ax1.set_ylim(0, max(feature_values) * 1.2)

# Prediction result display
ax2.axis('off')
result_text = f"Predicted Final Score\n\n{prediction[0]:.2f}"
ax2.text(0.5, 0.5, result_text, 
         fontsize=40, fontweight='bold', 
         ha='center', va='center',
         bbox=dict(boxstyle='round,pad=0.8', facecolor='#FFE66D', edgecolor='black', linewidth=2))

plt.tight_layout()
plt.savefig('output/prediction_visualization.png', dpi=300, bbox_inches='tight')
plt.close()

print("Predicted Score:", prediction[0])
print("Prediction visualization saved to output/prediction_visualization.png")