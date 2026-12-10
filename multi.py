import matplotlib.pyplot as plt

data = {
    'Maths': [80, 90, 70, 85, 95, 60],
    'Science': [75, 88, 68, 82, 90, 55],
    'English': [85, 92, 72, 88, 96, 65],
    'Tamil': [90, 95, 75, 88, 98, 70]
}
df = pd.DataFrame(data)


numeric_df = df.select_dtypes(include='number')
corr = numeric_df.corr()

plt.figure(figsize=(7, 5))
plt.imshow(corr, cmap='coolwarm', vmin=-1, vmax=1)
plt.colorbar(label='Correlation')
plt.xticks(range(len(corr.columns)), corr.columns, rotation=45)
plt.yticks(range(len(corr.columns)), corr.columns)
plt.title('Correlation Heatmap')
plt.tight_layout()
plt.show()