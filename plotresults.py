import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

df = pd.read_csv('results.csv')
# print(df.head(10))
df['r2percentage'] = df['rsquared']*100


fig = plt.figure(figsize=(16, 12))
gs = fig.add_gridspec(2, 2, height_ratios=[2, 1], hspace=0.3, wspace=0.3)
ax1 = fig.add_subplot(gs[:, 0])

# Two smaller subplots on bottom row
ax2 = fig.add_subplot(gs[0, 1])
ax3 = fig.add_subplot(gs[1, 1])

# Left subplot: Filter data for only 2 layers
df_2_layers = df[df['Num_RNN_layers'] == 2]

sns.lineplot(data=df_2_layers, x='seq_length', y='r2percentage', hue='Model', 
             style='Model', linewidth=3, palette='bright', marker='o', ax=ax1)
ax1.set_xlabel('Sequence Length', fontsize=14)
ax1.set_ylabel('R-Squared', fontsize=14)
# axes[0].set_title('Hyperparameter Analysis (2 Layers)', fontsize=16)
ax1.legend(title='Model', fontsize=10, title_fontsize=11)
ax1.text(0.5, -0.1, '(a)', transform=ax1.transAxes, fontsize=16, ha='center', va='top')


sns.lineplot(data=df_2_layers, x='seq_length', y='rmse', hue='Model', 
             style='Model', linewidth=3, palette='bright', marker='o', ax=ax2)
ax2.set_xlabel('Sequence Length', fontsize=14)
ax2.set_ylabel('RMSE', fontsize=14)
# axes[0].set_title('Hyperparameter Analysis (2 Layers)', fontsize=16)
ax2.legend(title='Model', fontsize=10, title_fontsize=11)
ax2.text(0.5, -0.15, '(b)', transform=ax2.transAxes, fontsize=16, ha='center', va='top')

specific_model = 'ConvGRU'  # Replace with your model name
df_specific_model = df[df['seq_length'] == 1]
sns.lineplot(data=df_specific_model, x='Num_RNN_layers', y='r2percentage', hue='Model',
             style='Model',linewidth=3, color='red', marker='o', markersize=8, ax=ax3)
ax3.set_xlabel('Number of RNN Layers', fontsize=14)
ax3.set_ylabel('R-Squared', fontsize=14)
# axes[1].set_title(f'R-Squared vs Number of RNN Layers', fontsize=16)
ax3.set_xticks([1, 2, 3])  # Ensure all layer numbers are shown
ax3.legend(title='Model', fontsize=9, title_fontsize=10)
# ax3.grid(True, alpha=0.3)
ax3.text(0.5, -0.3, '(c)', transform=ax3.transAxes, fontsize=16, ha='center', va='top')

# plt.tight_layout()
plt.show()