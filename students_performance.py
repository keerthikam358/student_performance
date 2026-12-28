
# Student Performance Analysis using EDA

# Step 1: Import Libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Step 2: Create Dataset
data = {
    'StudentID': [1, 2, 3, 4, 5, 6, 7, 8],
    'Department': ['IT', 'CSE', 'IT', 'ECE', 'CSE', 'IT', 'ECE', 'CSE'],
    'StudyHours': [2, 4, 3, 1, 5, 4, 2, 6],
    'Attendance': [75, 90, 82, 60, 95, 88, 70, 98],
    'AssignmentScore': [65, 85, 75, 50, 92, 80, 62, 96],
    'Marks': [58, 82, 70, 45, 90, 78, 55, 94]
}

df = pd.DataFrame(data)

# Step 3: Inspect the Data
print("\nFIRST FIVE ROWS")
print(df.head())

print("\nDATASET SHAPE")
print(df.shape)

print("\nDATA INFORMATION")
df.info()

print("\nMISSING VALUES")
print(df.isnull().sum())

print("\nDUPLICATE ROWS")
print(df.duplicated().sum())

print("\nDESCRIPTIVE STATISTICS")
print(df.describe())

# Step 4: Display All Four Graphs
plt.figure(figsize=(12, 8))

# 1. Histogram
plt.subplot(2, 2, 1)
plt.hist(df['Marks'], bins=5, edgecolor='black')
plt.title('Histogram of Marks')
plt.xlabel('Marks')
plt.ylabel('Students')

# 2. Bar Chart
plt.subplot(2, 2, 2)
avg_marks = df.groupby('Department')['Marks'].mean()
avg_marks.plot(kind='bar', edgecolor='black')
plt.title('Average Marks by Department')
plt.xlabel('Department')
plt.ylabel('Average Marks')

# 3. Scatter Plot
plt.subplot(2, 2, 3)
plt.scatter(df['StudyHours'], df['Marks'])
plt.title('Study Hours vs Marks')
plt.xlabel('Study Hours')
plt.ylabel('Marks')

# 4. Box Plot
plt.subplot(2, 2, 4)
sns.boxplot(y=df['Marks'])
plt.title('Box Plot of Marks')
plt.ylabel('Marks')

plt.tight_layout()
plt.savefig('all_graphs.png')
plt.show()

# Step 5: Correlation Matrix
print("\nCORRELATION MATRIX")

correlation = df[
    ['StudyHours', 'Attendance',
     'AssignmentScore', 'Marks']
].corr()

print(correlation)

# Step 6: Correlation Heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(correlation, annot=True, cmap='coolwarm')
plt.title('Correlation Heatmap')
plt.tight_layout()
plt.savefig('correlation_heatmap.png')
plt.show()

# Step 7: Department-wise Comparison
print("\nDEPARTMENT-WISE MARKS")

print(df.groupby('Department')['Marks'].agg(
    ['count', 'mean', 'median']
))

# Step 8: Project Findings
print("\nPROJECT FINDINGS")

print("1. CSE department has the highest average marks.")
print("2. Study hours show a positive correlation with marks.")
print("3. Attendance also shows a positive correlation with marks.")

print("\nPROJECT LIMITATION")
print("This dataset contains only 8 students.")
print("Therefore, the results cannot be generalized to all students.")

print("\nPROJECT COMPLETED SUCCESSFULLY!")
  