# Customer Segmentation using K-Means Clustering

## Overview

This project performs customer segmentation using **K-Means Clustering** and visualizes the results using **Principal Component Analysis (PCA)**.

The objective is to group customers with similar purchasing behavior into meaningful segments that can help businesses improve marketing strategies, customer retention, and sales performance.

---

## Features

* Synthetic customer dataset generation
* Data preprocessing using StandardScaler
* Optimal cluster selection using:

  * Elbow Method
  * Silhouette Score
* Customer segmentation using K-Means
* PCA-based 2D visualization
* Cluster profiling and business interpretation
* Heatmap visualization of cluster characteristics

---

## Technologies Used

* Python
* NumPy
* Pandas
* Matplotlib
* Seaborn
* Scikit-Learn

---

## Dataset Features

The synthetic dataset contains:

| Feature         | Description                         |
| --------------- | ----------------------------------- |
| Age             | Customer age                        |
| Annual_Income_k | Annual income (in thousands)        |
| Spending_Score  | Spending score assigned by business |
| Purchase_Freq   | Purchase frequency                  |
| Avg_Order_Value | Average order value                 |

---

## Project Workflow

1. Generate customer dataset
2. Standardize features
3. Determine optimal number of clusters
4. Train K-Means clustering model
5. Evaluate clustering performance
6. Apply PCA for dimensionality reduction
7. Visualize customer segments
8. Analyze cluster profiles

---

## Output Files

After execution, the following files are generated:

### 1. Elbow and Silhouette Analysis

`elbow_silhouette.png`

Shows:

* Elbow Method
* Silhouette Score

Used to determine the optimal value of K.

---

### 2. PCA Cluster Visualization

`clusters_pca.png`

Displays customer groups in 2D space using PCA.

---

### 3. Cluster Heatmap

`cluster_heatmap.png`

Shows average feature values for each cluster.

---

## Business Segments Identified

Example customer categories:

* High Value Shoppers
* Affluent Low Spenders
* Budget Shoppers
* Moderate Spenders

These segments can help businesses create targeted marketing campaigns.

---

## Installation

```bash
pip install numpy pandas matplotlib seaborn scikit-learn
```

---

## Run the Project

```bash
python customer_segmentation.py
```

---

## Sample Output

```text
Optimal Clusters : 4
Silhouette Score : 0.41

Cluster 0 : High Value Shoppers
Cluster 1 : Budget Shoppers
Cluster 2 : Moderate Spenders
Cluster 3 : Affluent Low Spenders
```

---

## Future Improvements

* Real-world customer dataset integration
* Interactive dashboard using Streamlit
* Customer churn prediction
* Personalized recommendation engine
* Automated cluster reporting

---

## Author

**Divya Nimbalkar**

AI/ML Engineer | Data Science Enthusiast

GitHub: https://github.com/divya-09nimbalkar

---

## License

This project is open-source and available for educational purposes.
