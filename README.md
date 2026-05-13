Diabetes Readmission Prediction using Machine Learning
📖 Overview

This project predicts whether a diabetic patient will be readmitted to the hospital using Machine Learning.
The model is built using Logistic Regression and trained on a healthcare dataset containing patient records.

The project includes:

Data preprocessing
Handling missing values
Data visualization
Feature encoding
Model training
Accuracy evaluation
Confusion matrix visualization
🚀 Technologies Used
Python
Pandas
NumPy
Matplotlib
Seaborn
Scikit-learn
📂 Project Structure
Diabetes-Readmission-Prediction/
│
├── diabetic_data.xls
├── diabetes_prediction.py
├── README.md
📊 Dataset

The dataset contains hospital records of diabetic patients including:

Patient demographics
Admission details
Medical conditions
Readmission status
Target Variable
Value	Meaning
NO	Not Readmitted
>30	Readmitted after 30 days
<30	Readmitted within 30 days

For prediction:

NO = 0
>30 / <30 = 1
⚙️ Features of the Project

✅ Missing value handling
✅ Data visualization using Seaborn
✅ One-hot encoding for categorical columns
✅ Logistic Regression model
✅ Accuracy score evaluation
✅ Classification report
✅ Confusion matrix heatmap

🧠 Machine Learning Workflow
1. Load Dataset
df = pd.read_csv("diabetic_data.xls")
2. Handle Missing Values
df.replace('?', np.nan, inplace=True)
df.fillna(0, inplace=True)
3. Convert Target Column
df['readmitted'] = df['readmitted'].replace({
    'NO': 0,
    '>30': 1,
    '<30': 1
})
4. Train Logistic Regression Model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)
📈 Visualization
Readmitted Patients Count
Shows the number of patients readmitted vs not readmitted.
Confusion Matrix
Displays model prediction performance.
📋 Model Evaluation

The project evaluates the model using:

Accuracy Score
Precision
Recall
F1-Score
Confusion Matrix
▶️ How to Run the Project
Step 1: Install Dependencies
pip install pandas numpy matplotlib seaborn scikit-learn
Step 2: Run the Python File
python diabetes_prediction.py
📌 Output

The program displays:

Dataset information
Accuracy score
Classification report
Confusion matrix
Visualization graphs
🔮 Future Improvements
Use advanced ML models like:
Random Forest
XGBoost
Neural Networks
Improve feature engineering
Deploy using Streamlit
Add real-time prediction interface
👨‍💻 Author

Tejas L
MCA Student | Data Science & Machine Learning Enthusiast

📜 License

This project is for educational and research purposes.
