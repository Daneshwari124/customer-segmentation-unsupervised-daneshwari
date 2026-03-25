# 🧠 Customer Segmentation using Unsupervised Learning

## 📌 Project Overview
This project focuses on segmenting customers based on their purchasing behavior using **unsupervised machine learning techniques**. The goal is to identify different groups of customers to help businesses make better marketing decisions.

---

## 🎯 Objectives
- Perform customer segmentation using transaction data  
- Apply multiple clustering algorithms  
- Compare performance of models  
- Analyze customer behavior using RFM technique  

---

## 📂 Dataset
- Dataset used: E-commerce customer transaction data  
- Contains details like:
  - Invoice ID  
  - Product description  
  - Quantity  
  - Price  
  - Customer ID  
  - Country  

📁 File location:data/raw/dataset.csv

---

## ⚙️ Technologies Used
- Python  
- Pandas  
- NumPy  
- Scikit-learn  
- Matplotlib  

---

## 🧪 Methodology

### 1. Data Preprocessing
- Removed missing values  
- Converted date columns  
- Cleaned invalid entries  

### 2. Feature Engineering
- Created **RFM features**:
  - Recency (last purchase)
  - Frequency (number of purchases)
  - Monetary (total spending)

### 3. Scaling
- Standardized features for better clustering performance  

---

## 🤖 Algorithms Used

### 🔹 K-Means Clustering
- Partitions data into K clusters  
- Simple and efficient  

### 🔹 DBSCAN
- Density-based clustering  
- Can detect noise and outliers  

### 🔹 Gaussian Mixture Model (GMM)
- Probabilistic clustering method  
- Soft clustering approach  

---

## 📊 Results

| Algorithm | Score |
|----------|------|
| K-Means  | 0.35 |
| DBSCAN   | 0.71 |
| GMM      | 0.09 |

👉 **DBSCAN performed the best** based on silhouette score.

---

## ▶️ How to Run

```bash
pip install -r requirements.txt
python main.py

