import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import DBSCAN
import joblib

from utils.preprocessing import load_data, preprocess_data

# ------------------------
# Load and preprocess data
# ------------------------
df = load_data("data/transactions.csv")
df, X, X_scaled, scaler = preprocess_data(df)

# ------------------------
# DBSCAN Model
# ------------------------
dbscan = DBSCAN(eps=0.7, min_samples=5)   # tune eps
labels = dbscan.fit_predict(X_scaled)

# Save model
joblib.dump(dbscan, "models/dbscan_model.pkl")

# Add results to dataframe
df["Cluster"] = labels
df["Outlier"] = df["Cluster"] == -1

# ------------------------
# Visualization
# ------------------------
plt.figure(figsize=(10,6))
sns.scatterplot(
    x=df["Amount"],
    y=df["Time(min)"],
    hue=df["Outlier"],
    palette={True: "red", False: "blue"},
    alpha=0.7
)
plt.title("Banking Transactions - DBSCAN Outlier Detection", fontsize=16)
plt.xlabel("Transaction Amount", fontsize=12)
plt.ylabel("Transaction Time (minutes)", fontsize=12)
plt.legend(title="Outlier", labels=["Normal", "Outlier"])
plt.grid(alpha=0.3)
plt.show()

# ------------------------
# Summary Report
# ------------------------
print("Number of transactions:", len(df))
print("Detected Outliers:", df['Outlier'].sum())
print("\nSample Outlier Transactions:")
print(df[df["Outlier"]].head())
