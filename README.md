# Task 2: Exploratory Data Analysis (EDA) on Titanic Dataset

## 1. Project Overview

This project focuses on performing **Exploratory Data Analysis (EDA)** on the Titanic dataset using Python and its popular data analysis and visualization libraries.

Exploratory Data Analysis is an important step in the data science and machine learning workflow. It helps us understand the structure, characteristics, patterns, relationships, and inconsistencies present in a dataset before applying machine learning algorithms.

In this project, the Titanic dataset is explored using statistical methods and visualizations to identify patterns related to passenger demographics, ticket classes, fares, and survival rates.

The analysis helps understand which passenger characteristics may have influenced survival during the Titanic disaster.

## 2. Objective

The main objective of this project is to understand the dataset through statistical analysis and visual exploration.

The key objectives are:

- Load and understand the Titanic dataset.
- Examine the dataset structure, dimensions, and data types.
- Calculate summary statistics such as mean, median, standard deviation, and variance.
- Identify missing values and analyze their distribution.
- Use histograms to understand numerical feature distributions.
- Use boxplots to identify outliers and understand data spread.
- Analyze relationships between different features.
- Generate pairplots and correlation heatmaps.
- Identify patterns, trends, skewness, and possible anomalies.
- Draw meaningful conclusions from the visualizations.

## 3. Dataset Information

**Dataset:** Titanic - Machine Learning from Disaster

**Source:** [Kaggle Titanic Dataset](https://www.kaggle.com/competitions/titanic/data)

The dataset contains information about passengers who travelled on the Titanic.

The training dataset (`train.csv`) contains passenger information along with the target variable `Survived`, which indicates whether a passenger survived.

### Important Features

| Feature | Description |
|---|---|
| PassengerId | Unique identification number of each passenger |
| Survived | Survival status (0 = No, 1 = Yes) |
| Pclass | Passenger ticket class (1 = First, 2 = Second, 3 = Third) |
| Name | Name of the passenger |
| Sex | Gender of the passenger |
| Age | Age of the passenger |
| SibSp | Number of siblings or spouses aboard |
| Parch | Number of parents or children aboard |
| Ticket | Ticket identification number |
| Fare | Passenger ticket fare |
| Cabin | Cabin identification |
| Embarked | Port of embarkation (C = Cherbourg, Q = Queenstown, S = Southampton) |

## 4. Technologies and Libraries Used

The project uses the following technologies:

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data loading, manipulation, and analysis |
| NumPy | Numerical computations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualizations |
| Plotly | Interactive visualizations |
| Google Colab | Cloud-based notebook environment |

## 5. Project Implementation

The analysis is performed through the following steps.

### Step 1: Importing Libraries

Imported the required Python libraries:

- Pandas
- NumPy
- Matplotlib
- Seaborn
- Plotly

These libraries are used for data manipulation, statistical calculations, and visualization.

### Step 2: Loading the Dataset

Loaded the Titanic dataset using Pandas.

```python
import pandas as pd

df = pd.read_csv("train.csv")
```

The dataset was inspected using:

- `head()` – Displays the first five records.
- `tail()` – Displays the last five records.
- `shape` – Displays the number of rows and columns.
- `info()` – Displays column names, data types, and non-null counts.
- `describe()` – Generates statistical summaries.
- `dtypes` – Displays data types of individual columns.

### Step 3: Missing Value Analysis

Missing values were examined to understand data completeness.

The following methods were used:

- `isnull().sum()` – Counts missing values in each column.
- `isnull().mean() * 100` – Calculates the percentage of missing values.
- Seaborn heatmap – Visualizes the distribution of missing values.

This analysis helps identify incomplete features that may require attention during data preprocessing.

### Step 4: Summary Statistics

Statistical measures were calculated for numerical features.

The analysis includes:

- Mean – Average value.
- Median – Middle value.
- Mode – Most frequently occurring value.
- Standard deviation – Measures data spread.
- Variance – Measures the squared deviation from the mean.
- Minimum and maximum – Identify the smallest and largest values.

These measures help understand the central tendency and variability of numerical data.

### Step 5: Univariate Analysis

Univariate analysis examines one feature at a time.

The following visualizations were generated:

**Histograms**

Used to understand the distribution of numerical features such as:

- Age
- Fare

**Count plots**

Used to examine categorical features such as:

- Sex
- Pclass
- Embarked
- Survived

These visualizations help identify frequency distributions and imbalances in the dataset.

### Step 6: Outlier Analysis Using Boxplots

Boxplots were created for numerical features such as:

- Age
- Fare
- SibSp
- Parch

Boxplots help identify:

- Median values.
- Lower and upper quartiles.
- Interquartile range (IQR).
- Potential outliers.

Outliers were investigated as part of EDA. They were not automatically removed because unusual values may contain meaningful information.

### Step 7: Bivariate Analysis

Bivariate analysis examines the relationship between two variables.

The following relationships were explored:

- Survival rate by gender.
- Survival rate by passenger class.
- Relationship between age and fare.

These visualizations help identify how passenger characteristics relate to survival outcomes.

### Step 8: Pairplot Analysis

A pairplot was generated using selected numerical features:

- Age
- Fare
- SibSp
- Parch
- Survived

The `Survived` feature was used to distinguish survival groups.

Pairplots help visualize relationships and distributions across multiple numerical features simultaneously.

### Step 9: Correlation Analysis

A correlation matrix was generated using numerical features.

A Seaborn heatmap was used to visualize the correlation coefficients.

Correlation values range from -1 to +1:

- +1 indicates perfect positive correlation.
- -1 indicates perfect negative correlation.
- 0 indicates no linear correlation.

Correlation analysis helps identify relationships between numerical features and investigate possible multicollinearity.

**Note:** Correlation does not necessarily imply causation.

### Step 10: Skewness Analysis

Skewness was calculated to understand the shape of numerical feature distributions.

- Positive skewness: Distribution has a longer right tail.
- Negative skewness: Distribution has a longer left tail.
- Approximately zero skewness: Distribution is relatively symmetric.

Histograms were also used to visually examine skewness.

### Step 11: Interactive Visualizations Using Plotly

Plotly was used to create interactive visualizations.

The interactive charts allow users to explore data points and compare passenger characteristics.

Examples include:

- Survival distribution by gender.
- Relationship between age and fare.

Interactive visualizations provide additional flexibility when exploring the dataset.

## 6. Visualizations Generated

The notebook generates visualizations to support the analysis.

| Visualization | Purpose |
|---|---|
| Missing Values Heatmap | Identifies missing data |
| Survival Count Plot | Shows the number of survivors and non-survivors |
| Age Distribution | Examines passenger age distribution |
| Fare Distribution | Examines ticket fare distribution |
| Categorical Distribution | Compares categorical feature frequencies |
| Numerical Boxplots | Identifies potential outliers |
| Survival by Gender | Compares survival across genders |
| Survival by Passenger Class | Compares survival across ticket classes |
| Age vs Fare Scatter Plot | Examines the relationship between age and fare |
| Pairplot | Shows relationships between selected numerical features |
| Correlation Heatmap | Displays correlations between numerical features |
| Feature Correlation Heatmap | Examines correlations among input features |
| Plotly Interactive Charts | Supports interactive data exploration |

All generated visualizations are stored in the `outputs/` directory.

## 7. Key Observations and Findings

The following aspects are investigated during the analysis:

1. **Passenger Survival:** The distribution of survivors and non-survivors is examined to understand the target variable.

2. **Gender and Survival:** Survival rates are compared across male and female passengers to identify differences.

3. **Passenger Class:** Survival patterns are analyzed across first, second, and third-class passengers.

4. **Age Distribution:** The age histogram is used to understand the passenger age distribution and identify unusual values.

5. **Fare Distribution:** The fare distribution is examined for skewness and potential extreme values.

6. **Missing Data:** Features containing missing values are identified to understand the dataset's completeness.

7. **Feature Relationships:** Correlation analysis is used to investigate relationships between numerical features.

8. **Outliers:** Boxplots are used to detect potential outliers in numerical columns.

*Note: These are the areas investigated by the notebook. The final observations should be updated according to the actual results generated during execution.*

## 8. Project Structure

```text
Task-2-Exploratory-Data-Analysis/
│
├── dataset/
│   └── train.csv
│
├── outputs/
│   ├── missing_values.png
│   ├── survival_count.png
│   ├── age_distribution.png
│   ├── fare_distribution.png
│   ├── categorical_distribution.png
│   ├── numerical_boxplots.png
│   ├── survival_by_sex.png
│   ├── survival_by_class.png
│   ├── age_fare_scatter.png
│   ├── pairplot.png
│   ├── correlation_heatmap.png
│   ├── feature_correlation.png
│   ├── plotly_survival.html
│   └── plotly_age_fare.html
│
├── eda_analysis.ipynb
├── README.md
├── requirements.txt
└── .gitignore
```

*The output filenames listed above should match the files actually generated by your notebook.*

## 9. How to Run the Project

### Option 1: Using Google Colab

1. Download the Titanic `train.csv` dataset from Kaggle.
2. Open Google Colab.
3. Upload `eda_analysis.ipynb`.
4. Upload `train.csv` when prompted by the notebook.
5. Execute the notebook cells sequentially.
6. View the statistical results and generated visualizations.
7. Download the generated output files if required.

### Option 2: Running Locally

Clone the repository:

```bash
git clone https://github.com/ankitharashmireddy/Task-2-Exploratory-Data-Analysis
```

Navigate to the project directory:

```bash
cd Task-2-Exploratory-Data-Analysis
```

Install the required libraries:

```bash
pip install -r requirements.txt
```

Launch Jupyter Notebook:

```bash
jupyter notebook
```

Open `eda_analysis.ipynb` and execute the cells.

Ensure that `train.csv` is available at the file path expected by the notebook.

## 10. Requirements

The project requires the following Python libraries:

```text
pandas
numpy
matplotlib
seaborn
plotly
```

These dependencies are listed in `requirements.txt`.

## 11. Learning Outcomes

Through this project, the following concepts and practical skills were explored:

- Understanding the structure and characteristics of a real-world dataset.
- Performing descriptive statistical analysis.
- Identifying and analyzing missing values.
- Understanding numerical and categorical data distributions.
- Detecting potential outliers using boxplots.
- Exploring relationships between features.
- Understanding correlation and multicollinearity.
- Identifying skewness in numerical distributions.
- Creating static and interactive visualizations.
- Drawing data-driven observations from exploratory analysis.

## 12. Conclusion

This project demonstrates the importance of Exploratory Data Analysis in the data science and machine learning workflow.

By applying statistical techniques and visualizations to the Titanic dataset, the project explores passenger characteristics, data distributions, missing values, potential outliers, and relationships between features.

The insights obtained from EDA can help guide subsequent data preprocessing, feature selection, and machine learning model development.

EDA provides a better understanding of the dataset and helps make informed decisions before building predictive models.

---

**Task:** 2 – Exploratory Data Analysis (EDA)  
**Dataset:** Titanic - Machine Learning from Disaster  
**Environment:** Google Colab / Jupyter Notebook  
**Language:** Python
