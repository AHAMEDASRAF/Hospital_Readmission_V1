import pandas as pd
import numpy as np
import joblib
from lightgbm import LGBMClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import os

def train_on_real_data():
    """
    Trains the model on the actual Hospital_Readmission.csv dataset
    using improved settings for better accuracy and recall.
    """
    # 1. Path to your real dataset
    data_path = 'data/Hospital_Readmission.csv'
    
    if not os.path.exists(data_path):
        print(f"\n❌ Error: '{data_path}' not found.")
        print("Please place your original 'Hospital_Readmission.csv' file inside the 'data/' folder.")
        return

    print("📂 Loading real dataset...")
    # Using the same engine/settings as your notebook
    df = pd.read_csv(data_path, engine="python", on_bad_lines="skip")
    
    # 2. Preprocessing
    # Drop Patient_ID if it exists
    if 'Patient_ID' in df.columns:
        df.drop('Patient_ID', axis=1, inplace=True)
    
    # Separate Features and Target
    if 'Readmitted' not in df.columns:
        print("❌ Error: 'Readmitted' column not found in the CSV.")
        return
        
    X = df.drop('Readmitted', axis=1)
    y = df['Readmitted']
    
    print("🛠️ Applying Feature Engineering...")
    # Reproducing your notebook's feature engineering
    X["Total_Visits"] = X["Number_Outpatient_Visits"] + X["Number_Emergency_Visits"] + X["Number_Inpatient_Visits"]
    X["Total_Treatment"] = X["Num_Lab_Procedures"] + X["Num_Procedures"]
    X["Treatment_Intensity"] = X["Num_Lab_Procedures"] + X["Num_Medications"] + X["Num_Procedures"]
    
    X["HighRiskPatient"] = ((X["Age"] >= 65) & (X["Number_Inpatient_Visits"] >= 2)).astype(int)
    X["FrequentVisitor"] = (X["Total_Visits"] >= 5).astype(int)
    X["LongStay"] = (X["Length_of_Stay"] >= 7).astype(int)
    
    # Ensure strict feature ordering for the Flask app
    feature_order = [
        'Age', 'Gender', 'Admission_Type', 'Primary_Diagnosis', 'Length_of_Stay',
        'Num_Lab_Procedures', 'Num_Medications', 'Num_Procedures', 'Number_Diagnoses',
        'Number_Outpatient_Visits', 'Number_Emergency_Visits', 'Number_Inpatient_Visits',
        'Insurance_Type', 'Discharge_Disposition', 'Has_Diabetes', 'Has_Hypertension',
        'Has_Heart_Disease', 'Has_Kidney_Disease', 'BMI', 'Smoking_Status',
        'Follow_Up_Scheduled', 'Medication_Adherence_Score', 'Billing_Amount',
        'Total_Visits', 'Total_Treatment', 'Treatment_Intensity',
        'HighRiskPatient', 'FrequentVisitor', 'LongStay'
    ]
    X = X[feature_order]
    
    # 3. Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # 4. Scaling
    print("⚖️ Scaling features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # 5. Improved Model Training
    # Calculate ratio to fix the 9% recall issue from your notebook
    ratio = (y_train == 0).sum() / (y_train == 1).sum()
    print(f"📈 Balancing classes (Ratio: {ratio:.2f})...")
    
    model = LGBMClassifier(
        n_estimators=1000,
        learning_rate=0.05,
        max_depth=8,
        num_leaves=31,
        scale_pos_weight=ratio, # This is the key improvement
        random_state=42,
        importance_type='gain'
    )
    
    print("🚀 Training improved LightGBM model...")
    model.fit(X_train_scaled, y_train)
    
    # 6. Evaluation
    y_pred = model.predict(X_test_scaled)
    print("\n✅ Model Training Complete!")
    print(f"Final Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # 7. Save the "Real" Artifacts
    os.makedirs('models', exist_ok=True)
    joblib.dump(model, 'models/readmission_model.pkl')
    joblib.dump(scaler, 'models/scaler.pkl')
    print("\n✨ Real-data model and scaler saved to 'models/' folder.")
    print("You can now run 'python app.py' to use the real model.")

if __name__ == "__main__":
    train_on_real_data()
