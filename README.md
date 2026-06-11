# Customer Activity Segmentation

A data science project that cleans and analyzes member activity data for "ABC Company" (a loyalty/membership program) and groups customers into segments using K-Means clustering, so the company can recommend activities and promotions that match each customer's interests.

## Business Context

ABC Company runs a membership program where customers earn points and redeem them for benefits such as store/hotel/hospital discounts and event invitations (concerts, travel, shopping, cooking workshops, flower arranging, family activities, etc.).

The company wants to use each member's `lifestyle` and `favorite` activity attributes to decide which activities to invite them to. The problem is that many members never filled in these fields (recorded as `"other"`), so the company has no signal for what to recommend to them.

This project addresses that by:

1. **Cleaning** the raw member dataset (invalid ages, inconsistent category labels, age/education/occupation inconsistencies).
2. **Imputing** missing `lifestyle` and `favorite` values with a Random Forest classifier trained on the members who did provide that information.
3. **Clustering** members with K-Means (using `lifestyle`, `favorite`, and `activity`) to produce customer segments, each with a suggested activity/promotion strategy.
4. Demonstrating how a **brand-new customer** with no recorded `activity` can be handled with the same imputation + clustering pipeline.

## Tech Stack

- Python 3
- pandas / NumPy – data loading and manipulation
- scikit-learn – `RandomForestClassifier`, `HistGradientBoostingClassifier`, `KMeans`, `OrdinalEncoder`, `LabelEncoder`, `StandardScaler`, `train_test_split`, `permutation_importance`, evaluation metrics
- seaborn / Matplotlib – exploratory data analysis and visualizations
- Jupyter Notebook

## Project Structure

```
Customer Segmentation for Activity Recommendation/
├── customer_segmentation.ipynb       # Main analysis notebook
├── data/
│   └── MemberActivity.csv
├── requirements.txt
└── README.md
```

## Dataset

`data/MemberActivity.csv` contains one row per recorded member activity, with the following columns:

| Column       | Description                                      |
|--------------|---------------------------------------------------|
| `Age`        | Member's age                                       |
| `gender`     | Member's gender                                    |
| `occupation` | Member's occupation                                |
| `education`  | Member's education level                           |
| `lifestyle`  | Member's self-reported lifestyle (or `other`)      |
| `favorite`   | Member's favorite activity type (or `other`)       |
| `zone`       | Member's district (Bangkok)                        |
| `activity`   | Type of activity attended                          |
| `month`      | Month the activity took place                      |
| `place`      | Venue where the activity took place                |

## Setup

1. **Create a virtual environment**

   ```bash
   python3 -m venv venv
   ```

2. **Activate it**

   ```bash
   # macOS / Linux
   source venv/bin/activate

   # Windows
   venv\Scripts\activate
   ```

3. **Install dependencies**

   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. **Run all cells from top to bottom**

   ```bash
   jupyter notebook customer_segmentation.ipynb
   ```

## Notebook Walkthrough (`customer_segmentation.ipynb`)

1. **Business Understanding** – background on ABC Company and the problem being solved.
2. **Data Understanding & Preparation** – checks for missing/duplicate values, fixes invalid ages (`#VALUE!`, negative values), cross-checks `Age` against `education` and `occupation` to remove implausible records, and fixes inconsistent category labels (e.g. `healty` → `healthy`).
3. **Imputation of `other` values** – trains Random Forest classifiers to fill in missing `lifestyle` and `favorite` values, with feature importance plots and accuracy/classification reports.
4. **Modeling** – ordinal-encodes `lifestyle`, `favorite`, and `activity`, scales the features, then uses the elbow method and silhouette scores to choose `k=6` for K-Means clustering.
5. **Summary** – describes the resulting 6 customer segments and a suggested activity/promotion idea for each.
6. **New Case** – shows how a new customer with a missing `activity` value would be imputed and assigned to a segment.

