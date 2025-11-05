# 🤖 Deep Learning Project – Autoencoders & Transformer Classifier

This repository includes two implemented modules from the assignment:

- **Part 2:** Autoencoders for **anomaly detection** on S.M.A.R.T. drive telemetry data  
- **Part 4:** Transformer-based model for **text classification**

---

## 📊 Datasets Used

### 🧩 Part 2 – Autoencoder (Anomaly Detection)
**Dataset:** S.M.A.R.T. Hard-Drive Sensor Dataset  
- Contains about **90+ S.M.A.R.T. features** collected from operational hard drives.  
- Includes per-day records with attributes such as read error rate, power-on hours, and temperature.  
- Target variable indicates whether a drive failed soon after the record date.  

**Goal:**  
Detect potential drive failures (anomalies) using reconstruction error from autoencoders trained on healthy drive data.  
This is a typical **unsupervised anomaly-detection** setup where the model learns normal patterns and flags deviations.  

---

### 💬 Part 4 – Transformer Text Classifier
**Dataset:** Airline Tweets Dataset  
- Around **14 k tweets** labeled as *positive*, *neutral*, or *negative* sentiment.  
- Used for multi-class **sentiment classification**.  
- Texts were cleaned, tokenized, and padded for input into the Transformer model.  

**Goal:**  
Implement a **Transformer-based classifier** with positional encoding and regularization (dropout + L2) to improve test accuracy and prevent overfitting.

---

## 🧠 Implementations

### 🔹 Part 2 – Autoencoder Models
Three dense autoencoders were built and compared:
1. **ReLU Autoencoder**  
2. **Leaky ReLU Autoencoder**  
3. **Slim Autoencoder**  

All trained with **MSE loss** and **Adam optimizer** to reconstruct the input features.  
Model 2 achieved the best anomaly-detection performance with:
- Accuracy ≈ 94.9 %  
- Precision ≈ 0.001 3  
- Recall ≈ 0.189 6  
- F1 ≈ 0.002 5  

The imbalance between normal and failed drives leads to low precision, as discussed in the report.

---

### 🔹 Part 4 – Transformer Classifier
Implemented a **custom Transformer model** including:
- Token & positional embeddings  
- Multi-head attention encoder layers  
- Dense classifier head  

**Results summary:**
| Regularization | Test Loss | Test Accuracy |
|----------------|-----------|---------------|
| None | 0.4000 | 0.8633 |
| L2 Regularization | 0.3621 | 0.8783 |
| Dropout + L2 | 0.3315 | 0.8783 |

L2 and dropout improve model stability and accuracy compared with the baseline.

---

## ⚙️ Technologies
- **Python 3.10+**  
- **PyTorch** / TensorFlow (for autoencoders)  
- **NumPy, Pandas, scikit-learn**  
- **Matplotlib, Seaborn** (for visualizations)  

---

## 🚀 How to Run

```bash
# Clone
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>

# Install dependencies
pip install -r requirements.txt

# Run notebooks
jupyter notebook notebooks/part2_autoencoder.ipynb
jupyter notebook notebooks/part4_transformer_classifier.ipynb
