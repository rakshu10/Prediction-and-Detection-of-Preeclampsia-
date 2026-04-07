#!/usr/bin/env python3
"""Generate visual dataflow diagrams for the Maternal Health Prediction System"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

# Set style
plt.style.use('seaborn-v0_8-darkgrid')

def create_system_level_diagram():
    """Create Level 0 system dataflow diagram"""
    fig, ax = plt.subplots(figsize=(14, 10))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis('off')
    
    # Title
    ax.text(5, 9.5, 'System-Level Data Flow Diagram (Level 0)', 
            ha='center', fontsize=16, fontweight='bold')
    
    # External Entities (Top)
    entities = [
        ('Healthcare\nProfessional', 1.5, 8),
        ('Patient\nData', 5, 8),
        ('System\nAdministrator', 8.5, 8)
    ]
    
    for name, x, y in entities:
        box = FancyBboxPatch((x-0.6, y-0.3), 1.2, 0.6, 
                             boxstyle="round,pad=0.1", 
                             edgecolor='blue', facecolor='lightblue', linewidth=2)
        ax.add_patch(box)
        ax.text(x, y, name, ha='center', va='center', fontsize=9, fontweight='bold')
    
    # Main System
    system_box = FancyBboxPatch((2, 3.5), 6, 3, 
                                boxstyle="round,pad=0.1", 
                                edgecolor='green', facecolor='lightgreen', linewidth=3)
    ax.add_patch(system_box)
    ax.text(5, 6, 'Maternal Health Prediction System', 
            ha='center', fontsize=12, fontweight='bold')
    
    # Sub-components
    components = [
        ('Data\nProcessing', 3, 5.2),
        ('ML Model\nSelection', 5, 5.2),
        ('Prediction &\nAnalysis', 7, 5.2),
    ]
    
    for name, x, y in components:
        box = FancyBboxPatch((x-0.5, y-0.25), 1, 0.5, 
                             boxstyle="round,pad=0.05", 
                             edgecolor='darkgreen', facecolor='white', linewidth=1.5)
        ax.add_patch(box)
        ax.text(x, y, name, ha='center', va='center', fontsize=8)
    
    # Output Entities (Bottom)
    outputs = [
        ('Healthcare\nProfessional', 1.5, 1.5),
        ('Patient\nRecords', 5, 1.5),
        ('Database/\nLogs', 8.5, 1.5)
    ]
    
    for name, x, y in outputs:
        box = FancyBboxPatch((x-0.6, y-0.3), 1.2, 0.6, 
                             boxstyle="round,pad=0.1", 
                             edgecolor='red', facecolor='lightcoral', linewidth=2)
        ax.add_patch(box)
        ax.text(x, y, name, ha='center', va='center', fontsize=9, fontweight='bold')
    
    # Arrows - Input
    for x in [1.5, 5, 8.5]:
        arrow = FancyArrowPatch((x, 7.7), (x, 6.5), 
                               arrowstyle='->', mutation_scale=20, 
                               linewidth=2, color='blue')
        ax.add_patch(arrow)
    
    # Arrows - Output
    for x in [1.5, 5, 8.5]:
        arrow = FancyArrowPatch((x, 3.5), (x, 1.8), 
                               arrowstyle='->', mutation_scale=20, 
                               linewidth=2, color='red')
        ax.add_patch(arrow)
    
    # Labels
    ax.text(1.5, 7.2, 'Clinical Input', ha='center', fontsize=8, style='italic')
    ax.text(5, 7.2, 'Demographics', ha='center', fontsize=8, style='italic')
    ax.text(8.5, 7.2, 'Configuration', ha='center', fontsize=8, style='italic')
    
    ax.text(1.5, 2.5, 'Risk Report', ha='center', fontsize=8, style='italic')
    ax.text(5, 2.5, 'Predictions', ha='center', fontsize=8, style='italic')
    ax.text(8.5, 2.5, 'Audit Logs', ha='center', fontsize=8, style='italic')
    
    plt.tight_layout()
    plt.savefig('reports/diagrams/system_level_dataflow.png', dpi=300, bbox_inches='tight')
    print("✓ Created: system_level_dataflow.png")
    plt.close()

def create_prediction_flow_diagram():
    """Create detailed prediction flow diagram"""
    fig, ax = plt.subplots(figsize=(12, 14))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 14)
    ax.axis('off')
    
    # Title
    ax.text(5, 13.5, 'Prediction Pipeline Data Flow', 
            ha='center', fontsize=16, fontweight='bold')
    
    # Pipeline stages
    stages = [
        ('User Input\n(Clinical Data)', 12.5, 'lightblue'),
        ('Input Validation\n• Range checks\n• Type validation', 11, 'lightyellow'),
        ('Feature Engineering\n• Scaling\n• Selection', 9.5, 'lightgreen'),
        ('Model Selection\n• KNN / RF / GB / LR', 8, 'lightcoral'),
        ('Prediction\n• Probability scores', 6.5, 'plum'),
        ('Post-Processing\n• Calibration\n• SHAP', 5, 'peachpuff'),
        ('Output Generation\n• Risk level\n• Recommendations', 3.5, 'lightcyan'),
        ('Display to User', 2, 'lightblue')
    ]
    
    for i, (text, y, color) in enumerate(stages):
        box = FancyBboxPatch((3, y-0.5), 4, 1, 
                             boxstyle="round,pad=0.1", 
                             edgecolor='black', facecolor=color, linewidth=2)
        ax.add_patch(box)
        ax.text(5, y, text, ha='center', va='center', fontsize=9, fontweight='bold')
        
        # Add arrows between stages
        if i < len(stages) - 1:
            arrow = FancyArrowPatch((5, y-0.5), (5, stages[i+1][1]+0.5), 
                                   arrowstyle='->', mutation_scale=20, 
                                   linewidth=2, color='darkblue')
            ax.add_patch(arrow)
            
            # Add timing labels
            times = ['<10ms', '10-20ms', '5-15ms', '5-10ms', '10-30ms', '20-50ms', '10-20ms']
            if i < len(times):
                ax.text(7.5, (y + stages[i+1][1])/2, times[i], 
                       fontsize=8, style='italic', color='red')
    
    # Add total time
    ax.text(5, 0.5, 'Total Time: 60-155ms', 
            ha='center', fontsize=11, fontweight='bold', 
            bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7))
    
    plt.tight_layout()
    plt.savefig('reports/diagrams/prediction_flow.png', dpi=300, bbox_inches='tight')
    print("✓ Created: prediction_flow.png")
    plt.close()

def create_model_comparison_diagram():
    """Create model comparison flowchart"""
    fig, ax = plt.subplots(figsize=(14, 10))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 10)
    ax.axis('off')
    
    # Title
    ax.text(7, 9.5, 'Model Selection & Data Flow', 
            ha='center', fontsize=16, fontweight='bold')
    
    # Input
    input_box = FancyBboxPatch((5.5, 8), 3, 0.8, 
                               boxstyle="round,pad=0.1", 
                               edgecolor='blue', facecolor='lightblue', linewidth=2)
    ax.add_patch(input_box)
    ax.text(7, 8.4, 'Patient Data Input', ha='center', fontsize=10, fontweight='bold')
    
    # Decision diamond
    decision = mpatches.FancyBboxPatch((6, 6.5), 2, 1, 
                                       boxstyle="round,pad=0.1",
                                       edgecolor='orange', facecolor='lightyellow', linewidth=2)
    ax.add_patch(decision)
    ax.text(7, 7, 'Prediction\nType?', ha='center', va='center', fontsize=9, fontweight='bold')
    
    # Preeclampsia branch
    pre_models = [
        ('Basic KNN\n(Paper 1)\n81.5%', 2, 5),
        ('ICA-KNN\n(Paper 2)\n82.5%', 2, 3.5),
        ('Advanced ML\n(Paper 5)\n98.5%', 2, 2)
    ]
    
    ax.text(2, 6, 'Preeclampsia', ha='center', fontsize=9, fontweight='bold', color='blue')
    
    for name, x, y in pre_models:
        box = FancyBboxPatch((x-0.7, y-0.4), 1.4, 0.8, 
                             boxstyle="round,pad=0.05", 
                             edgecolor='green', facecolor='lightgreen', linewidth=1.5)
        ax.add_patch(box)
        ax.text(x, y, name, ha='center', va='center', fontsize=8)
    
    # Maternal Health branch
    mat_models = [
        ('Basic RF\n(Paper 3)\n69.5%', 12, 5),
        ('Enhanced\nSMOTE+RF\n(Paper 4)\n94.3%', 12, 3.5)
    ]
    
    ax.text(12, 6, 'Maternal Health', ha='center', fontsize=9, fontweight='bold', color='blue')
    
    for name, x, y in mat_models:
        box = FancyBboxPatch((x-0.7, y-0.4), 1.4, 0.8, 
                             boxstyle="round,pad=0.05", 
                             edgecolor='purple', facecolor='plum', linewidth=1.5)
        ax.add_patch(box)
        ax.text(x, y, name, ha='center', va='center', fontsize=8)
    
    # Arrows from decision
    arrow1 = FancyArrowPatch((6, 7), (2, 5.5), 
                            arrowstyle='->', mutation_scale=15, 
                            linewidth=2, color='blue')
    ax.add_patch(arrow1)
    
    arrow2 = FancyArrowPatch((8, 7), (12, 5.5), 
                            arrowstyle='->', mutation_scale=15, 
                            linewidth=2, color='purple')
    ax.add_patch(arrow2)
    
    # Output
    output_box = FancyBboxPatch((5.5, 0.5), 3, 0.8, 
                                boxstyle="round,pad=0.1", 
                                edgecolor='red', facecolor='lightcoral', linewidth=2)
    ax.add_patch(output_box)
    ax.text(7, 0.9, 'Risk Assessment + Explanation', ha='center', fontsize=10, fontweight='bold')
    
    # Arrows to output
    for x in [2, 12]:
        arrow = FancyArrowPatch((x, 1.5), (6.5 if x < 7 else 7.5, 1.3), 
                               arrowstyle='->', mutation_scale=15, 
                               linewidth=2, color='red')
        ax.add_patch(arrow)
    
    plt.tight_layout()
    plt.savefig('reports/diagrams/model_comparison_flow.png', dpi=300, bbox_inches='tight')
    print("✓ Created: model_comparison_flow.png")
    plt.close()

def create_feature_engineering_diagram():
    """Create feature engineering pipeline diagram"""
    fig, ax = plt.subplots(figsize=(12, 10))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 10)
    ax.axis('off')
    
    # Title
    ax.text(6, 9.5, 'Feature Engineering Pipeline', 
            ha='center', fontsize=16, fontweight='bold')
    
    # Raw features
    raw_box = FancyBboxPatch((4.5, 8), 3, 0.8, 
                             boxstyle="round,pad=0.1", 
                             edgecolor='blue', facecolor='lightblue', linewidth=2)
    ax.add_patch(raw_box)
    ax.text(6, 8.4, 'Raw Features (11-14)', ha='center', fontsize=10, fontweight='bold')
    
    # Feature selection methods
    methods = [
        ('ICA\n30 countries\n20 epochs\n→ 5 features', 2, 6, 'lightgreen'),
        ('SPD\nCorrelation\nClustering\n→ 10 features', 6, 6, 'lightyellow'),
        ('Baseline\nAll features\n→ 11 features', 10, 6, 'lightcoral')
    ]
    
    for name, x, y, color in methods:
        box = FancyBboxPatch((x-0.9, y-0.6), 1.8, 1.2, 
                             boxstyle="round,pad=0.1", 
                             edgecolor='black', facecolor=color, linewidth=2)
        ax.add_patch(box)
        ax.text(x, y, name, ha='center', va='center', fontsize=8, fontweight='bold')
        
        # Arrow from raw features
        arrow = FancyArrowPatch((6, 8), (x, 6.6), 
                               arrowstyle='->', mutation_scale=15, 
                               linewidth=1.5, color='blue')
        ax.add_patch(arrow)
    
    # Transformation
    transform_box = FancyBboxPatch((4, 4), 4, 1, 
                                   boxstyle="round,pad=0.1", 
                                   edgecolor='green', facecolor='lightgreen', linewidth=2)
    ax.add_patch(transform_box)
    ax.text(6, 4.5, 'Feature Transformation\n• StandardScaler • Encoding', 
            ha='center', va='center', fontsize=9, fontweight='bold')
    
    # Arrows to transformation
    for x in [2, 6, 10]:
        arrow = FancyArrowPatch((x, 5.4), (6, 5), 
                               arrowstyle='->', mutation_scale=15, 
                               linewidth=1.5, color='green')
        ax.add_patch(arrow)
    
    # SMOTE
    smote_box = FancyBboxPatch((4, 2.5), 4, 0.8, 
                               boxstyle="round,pad=0.1", 
                               edgecolor='purple', facecolor='plum', linewidth=2)
    ax.add_patch(smote_box)
    ax.text(6, 2.9, 'SMOTE (if imbalanced)\nBalance classes', 
            ha='center', va='center', fontsize=9, fontweight='bold')
    
    arrow = FancyArrowPatch((6, 4), (6, 3.3), 
                           arrowstyle='->', mutation_scale=15, 
                           linewidth=2, color='purple')
    ax.add_patch(arrow)
    
    # Output
    output_box = FancyBboxPatch((4, 1), 4, 0.8, 
                                boxstyle="round,pad=0.1", 
                                edgecolor='red', facecolor='lightcoral', linewidth=2)
    ax.add_patch(output_box)
    ax.text(6, 1.4, 'Ready for Training/Prediction', 
            ha='center', va='center', fontsize=10, fontweight='bold')
    
    arrow = FancyArrowPatch((6, 2.5), (6, 1.8), 
                           arrowstyle='->', mutation_scale=15, 
                           linewidth=2, color='red')
    ax.add_patch(arrow)
    
    plt.tight_layout()
    plt.savefig('reports/diagrams/feature_engineering_flow.png', dpi=300, bbox_inches='tight')
    print("✓ Created: feature_engineering_flow.png")
    plt.close()

def main():
    """Generate all diagrams"""
    import os
    os.makedirs('reports/diagrams', exist_ok=True)
    
    print("Generating dataflow diagrams...")
    create_system_level_diagram()
    create_prediction_flow_diagram()
    create_model_comparison_diagram()
    create_feature_engineering_diagram()
    print("\n✓ All diagrams generated successfully in reports/diagrams/")

if __name__ == '__main__':
    main()
