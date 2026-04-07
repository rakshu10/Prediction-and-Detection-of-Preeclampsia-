import pandas as pd
import numpy as np

np.random.seed(123)

patients = []
patient_names = [
    "Rachel Martinez", "Diana Thompson", "Patricia Garcia", "Laura Rodriguez",
    "Maria Hernandez", "Susan Lopez", "Carol Gonzalez", "Rebecca Perez",
    "Sharon Sanchez", "Cynthia Ramirez", "Kathleen Torres", "Amy Flores",
    "Angela Rivera", "Brenda Cooper", "Stephanie Bailey"
]

for i, name in enumerate(patient_names, 1):
    age = np.random.randint(22, 42)
    bmi = np.random.uniform(20.5, 35.8)
    
    if i % 4 == 0:
        systolic_bp = np.random.randint(145, 165)
        diastolic_bp = np.random.randint(92, 108)
    else:
        systolic_bp = np.random.randint(110, 138)
        diastolic_bp = np.random.randint(70, 88)
    
    mean_uta_pi = np.random.uniform(0.9, 2.1)
    gravidity = np.random.randint(1, 5)
    
    patients.append({
        'Patient_Name': name,
        'Patient_ID': f'TEST{i:03d}',
        'Age': age,
        'BMI': round(bmi, 1),
        'Systolic_BP': systolic_bp,
        'Diastolic_BP': diastolic_bp,
        'Mean_UtA_PI': round(mean_uta_pi, 2),
        'Gravidity': gravidity
    })

df = pd.DataFrame(patients)
df.to_csv('test_patients_15.csv', index=False)
print("Created test_patients_15.csv with 15 new patients")
print(df)
