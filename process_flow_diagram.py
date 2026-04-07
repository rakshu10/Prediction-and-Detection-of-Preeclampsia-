import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.style.use('default')
fig, ax = plt.subplots(figsize=(18, 22))
ax.set_xlim(0, 10)
ax.set_ylim(0, 28)
ax.axis('off')
fig.patch.set_facecolor('white')

# Colors
color_start = '#4CAF50'
color_process = '#2196F3'
color_decision = '#FF9800'
color_output = '#9C27B0'
color_end = '#F44336'

def add_box(ax, x, y, w, h, text, color, style='round'):
    box = FancyBboxPatch((x-w/2, y-h/2), w, h, boxstyle=f"{style},pad=0.1", 
                          facecolor=color, edgecolor='black', linewidth=2)
    ax.add_patch(box)
    ax.text(x, y, text, ha='center', va='center', fontsize=9, weight='bold', 
            color='white', wrap=True)

def add_arrow(ax, x1, y1, x2, y2, label=''):
    arrow = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='->', 
                           mutation_scale=20, linewidth=2, color='black')
    ax.add_patch(arrow)
    if label:
        mid_x, mid_y = (x1+x2)/2, (y1+y2)/2
        ax.text(mid_x+0.3, mid_y, label, fontsize=8, style='italic', 
                bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7))

# Title
ax.text(5, 27, 'Clinical Preeclampsia Detection & Prediction System', 
        ha='center', fontsize=16, weight='bold', 
        bbox=dict(boxstyle='round,pad=0.5', facecolor='lightblue'))
ax.text(5, 26.3, 'Process Flow Diagram', ha='center', fontsize=12, style='italic')

# START
add_box(ax, 5, 25, 2, 0.6, 'START', color_start, 'round')

# Step 1: Setup
add_arrow(ax, 5, 24.7, 5, 24)
add_box(ax, 5, 23.5, 3, 0.8, 'SETUP PHASE\nTrain Models\n(train_clinical_models.py)', color_process)

# Step 2: Load Dataset
add_arrow(ax, 5, 23.1, 5, 22.4)
add_box(ax, 5, 22, 2.8, 0.6, 'Load Training Dataset\n(preeclampsia_dataset.csv)', color_process)

# Step 3: Train Models
add_arrow(ax, 5, 21.7, 5, 21)
add_box(ax, 5, 20.5, 3.2, 0.8, 'Train Two Models:\n1. Detection Model (RF)\n2. Prediction Model (GB)', color_process)

# Step 4: Save Models
add_arrow(ax, 5, 20.1, 5, 19.4)
add_box(ax, 5, 19, 2.8, 0.6, 'Save Trained Models\n(assets/models/)', color_process)

# Step 5: Launch App
add_arrow(ax, 5, 18.7, 5, 18)
add_box(ax, 5, 17.5, 3, 0.8, 'APPLICATION PHASE\nLaunch Streamlit App\n(clinical_app.py)', color_start)

# Step 6: Load Models
add_arrow(ax, 5, 17.1, 5, 16.4)
add_box(ax, 5, 16, 2.5, 0.6, 'Load Trained Models\n& Initialize System', color_process)

# Decision: Analysis Type
add_arrow(ax, 5, 15.7, 5, 15)
add_box(ax, 5, 14.5, 2.5, 0.8, 'Select Analysis Type?', color_decision, 'round')

# Branch 1: Single Patient
add_arrow(ax, 5, 14.1, 2.5, 13.2, 'Single\nPatient')
add_box(ax, 2.5, 12.7, 2.2, 0.8, 'SINGLE PATIENT\nEnter Patient Data:\n- Name, ID\n- Clinical Parameters', color_process)

add_arrow(ax, 2.5, 12.3, 2.5, 11.6)
add_box(ax, 2.5, 11.2, 2, 0.6, 'Validate Input Data', color_process)

add_arrow(ax, 2.5, 10.9, 2.5, 10.2)
add_box(ax, 2.5, 9.8, 2.2, 0.6, 'Run Detection Model', color_process)

add_arrow(ax, 2.5, 9.5, 2.5, 8.8)
add_box(ax, 2.5, 8.4, 2.2, 0.6, 'Run Prediction Model', color_process)

add_arrow(ax, 2.5, 8.1, 2.5, 7.4)
add_box(ax, 2.5, 7, 2.2, 0.6, 'Calculate Risk Level\n& Severity', color_process)

add_arrow(ax, 2.5, 6.7, 2.5, 6)
add_box(ax, 2.5, 5.5, 2.4, 0.8, 'Generate Report:\n- Detection Result\n- Risk Assessment\n- Recommendations', color_output)

# Branch 2: Bulk Upload
add_arrow(ax, 5, 14.1, 7.5, 13.2, 'Bulk\nUpload')
add_box(ax, 7.5, 12.7, 2.2, 0.8, 'BULK ANALYSIS\nUpload CSV File\n(sample_patients.csv)', color_process)

add_arrow(ax, 7.5, 12.3, 7.5, 11.6)
add_box(ax, 7.5, 11.2, 2, 0.6, 'Parse CSV Data\nValidate Columns', color_process)

add_arrow(ax, 7.5, 10.9, 7.5, 10.2)
add_box(ax, 7.5, 9.8, 2.2, 0.6, 'Loop Through Patients', color_process)

add_arrow(ax, 7.5, 9.5, 7.5, 8.8)
add_box(ax, 7.5, 8.4, 2.2, 0.6, 'Run Both Models\nfor Each Patient', color_process)

add_arrow(ax, 7.5, 8.1, 7.5, 7.4)
add_box(ax, 7.5, 7, 2.2, 0.6, 'Aggregate Results\nby Detection Status', color_process)

add_arrow(ax, 7.5, 6.7, 7.5, 6)
add_box(ax, 7.5, 5.5, 2.4, 0.8, 'Generate Summary:\n- Total Analyzed\n- Positive/Negative Lists\n- CSV Export', color_output)

# Merge paths
add_arrow(ax, 2.5, 5.1, 5, 4.2)
add_arrow(ax, 7.5, 5.1, 5, 4.2)

# Display Results
add_box(ax, 5, 3.8, 3, 0.6, 'Display Results on Dashboard', color_output)

# Decision: Continue?
add_arrow(ax, 5, 3.5, 5, 2.8)
add_box(ax, 5, 2.4, 2.5, 0.6, 'Analyze Another?', color_decision, 'round')

# Loop back
add_arrow(ax, 6.25, 2.4, 8.5, 2.4, 'Yes')
add_arrow(ax, 8.5, 2.4, 8.5, 14.5)
add_arrow(ax, 8.5, 14.5, 6.25, 14.5)

# End
add_arrow(ax, 5, 2.1, 5, 1.4, 'No')
add_box(ax, 5, 1, 2, 0.6, 'END', color_end, 'round')

# Legend
legend_y = 0.3
ax.text(0.5, legend_y+0.5, 'LEGEND:', fontsize=10, weight='bold')
legend_items = [
    (color_start, 'Start/End Points'),
    (color_process, 'Process Steps'),
    (color_decision, 'Decision Points'),
    (color_output, 'Output/Results')
]
for i, (color, label) in enumerate(legend_items):
    y_pos = legend_y - i*0.15
    rect = mpatches.Rectangle((0.5, y_pos-0.05), 0.3, 0.1, facecolor=color, edgecolor='black')
    ax.add_patch(rect)
    ax.text(0.9, y_pos, label, fontsize=8, va='center')

# Key Features Box
features_text = '''KEY SYSTEM FEATURES:
✓ Dual Model Architecture (Detection + Prediction)
✓ Patient-Specific Identification (Name + ID)
✓ Risk Stratification (High/Moderate/Low/Minimal)
✓ Clinical Recommendations
✓ Single & Bulk Analysis Support
✓ Real-time Processing (<1 sec/patient)
✓ Medical-Grade Terminology'''

ax.text(5, 0.2, features_text, fontsize=7, ha='center', 
        bbox=dict(boxstyle='round,pad=0.5', facecolor='lightyellow', edgecolor='black', linewidth=2))

plt.tight_layout()
plt.savefig('process_flow_diagram.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.savefig('process_flow_diagram.pdf', bbox_inches='tight', facecolor='white')
print("✅ Process flow diagram generated successfully!")
print("📁 Saved as: process_flow_diagram.png and process_flow_diagram.pdf")
plt.show()
