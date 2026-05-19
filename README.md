# DL Lab 5: Decision Trees and Ensemble Methods

This project is a beginner-friendly lab that shows how to use tree-based machine learning models for a classification problem.

The notebook uses the `Social_Network_Ads.csv` dataset to predict whether a person purchased a product based on simple information such as gender, age, and estimated salary.

## Files in This Project

- `DL_Lab5.ipynb`: Jupyter Notebook containing the full code for loading data, preprocessing it, training models, and checking model performance.
- `Social_Network_Ads.csv`: Dataset used by the notebook.

## What This Lab Teaches

This lab explains the following machine learning steps:

1. Loading a dataset
2. Cleaning and preparing the data
3. Splitting the data into training and testing sets
4. Building a Decision Tree classifier
5. Checking model accuracy
6. Applying cost complexity pruning to reduce overfitting
7. Using Random Forest to improve performance
8. Using AdaBoost with decision stumps

## Dataset Explanation

The dataset contains information about users from a social network advertisement campaign.

Important columns:

- `User ID`: Unique ID of the user. This is removed because it does not help in prediction.
- `Gender`: Male or Female. This is converted into numbers because machine learning models work with numeric values.
- `Age`: Age of the user.
- `EstimatedSalary`: Estimated salary of the user.
- `Purchased`: Target column. It tells whether the user purchased the product.
  - `0` means not purchased
  - `1` means purchased

## Code Explanation

### 1. Importing Libraries

The notebook first imports the required Python libraries:

- `pandas` and `numpy` for data handling
- `train_test_split` for splitting data
- `LabelEncoder` for converting text values into numbers
- `DecisionTreeClassifier` for building a decision tree
- `accuracy_score` and `classification_report` for checking performance
- `RandomForestClassifier` and `AdaBoostClassifier` for ensemble learning
- `matplotlib` for plotting pruning results

### 2. Loading the Dataset

The dataset is loaded using:

```python
data = pd.read_csv("Social_Network_Ads.csv")
```

After loading, the notebook displays the first few rows and the shape of the dataset. This helps us understand what the data looks like and how many rows and columns it has.

### 3. Preprocessing the Data

The `User ID` column is removed because it is only an identifier and does not contain useful prediction information.

The `Gender` column contains text values, so it is converted into numbers using `LabelEncoder`.

For example:

- Male may become `1`
- Female may become `0`

This step is important because most machine learning models need numeric input.

### 4. Splitting Input and Output

The notebook separates the dataset into:

- `X`: Input features used for prediction
- `y`: Output label that the model should predict

Here, `Purchased` is the output column, and the remaining useful columns are input features.

### 5. Training and Testing Split

The data is split into two parts:

- Training data: Used to teach the model
- Testing data: Used to check how well the model performs on new data

The notebook uses 75% of the data for training and 25% for testing.

### 6. Building the Decision Tree

A Decision Tree classifier is created and trained on the training data.

A Decision Tree works like a flowchart. It asks questions about the data, such as:

- Is the user's age greater than a certain value?
- Is the estimated salary above a certain amount?

Based on these questions, it decides whether the user is likely to purchase the product.

### 7. Checking Accuracy

After training, the model makes predictions on both:

- Training data
- Testing data

Accuracy is then calculated for both. Training accuracy shows how well the model learned from the training data. Testing accuracy shows how well the model performs on unseen data.

If training accuracy is very high but testing accuracy is much lower, the model may be overfitting.

## What Is Overfitting?

Overfitting happens when a model learns the training data too closely, including unnecessary details or noise.

An overfitted model performs very well on training data but poorly on new data. This means it has memorized the data instead of learning useful patterns.

## Cost Complexity Pruning

Pruning is used to make a Decision Tree simpler.

In this notebook, cost complexity pruning tests different `ccp_alpha` values. A higher alpha usually makes the tree smaller and simpler.

The notebook plots training accuracy and testing accuracy for different alpha values. This helps find a better balance between learning enough and avoiding overfitting.

## Random Forest

Random Forest is an ensemble method. This means it combines many Decision Trees instead of using only one.

Each tree gives a prediction, and the Random Forest combines their results to make a final prediction.

Random Forest usually performs better than a single Decision Tree because it reduces overfitting and gives more stable results.

## AdaBoost

AdaBoost is another ensemble method.

It builds many small weak models, often called decision stumps. A decision stump is a very small Decision Tree, usually with only one main split.

AdaBoost trains models one after another. Each new model focuses more on the mistakes made by earlier models. This helps improve the final prediction.

## How to Run the Project

1. Open the project folder.
2. Start Jupyter Notebook or JupyterLab.
3. Open `DL_Lab5.ipynb`.
4. Run the cells from top to bottom.

Required Python libraries:

```bash
pip install pandas numpy scikit-learn matplotlib
```

## Summary

This lab demonstrates how a classification problem can be solved using Decision Trees and ensemble methods. It also shows why checking both training and testing performance is important, and how pruning, Random Forest, and AdaBoost can help reduce overfitting.
