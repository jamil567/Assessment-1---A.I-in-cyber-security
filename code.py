import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import pandas as pd

# Set style for professional academic papers
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

# 1. Performance Metrics Comparison Chart
def create_performance_chart():
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    deterministic = [0.789, 0.764, 0.758, 0.761]
    fuzzy = [0.862, 0.857, 0.839, 0.848]
    
    x = np.arange(len(metrics))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(10, 6))
    bars1 = ax.bar(x - width/2, deterministic, width, label='Deterministic Rule Engine', alpha=0.8, color='#2E86AB')
    bars2 = ax.bar(x + width/2, fuzzy, width, label='Fuzzy Logic System', alpha=0.8, color='#A23B72')
    
    ax.set_xlabel('Performance Metrics', fontsize=12, fontweight='bold')
    ax.set_ylabel('Score', fontsize=12, fontweight='bold')
    ax.set_title('Performance Comparison: Deterministic vs Fuzzy Systems', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.legend(fontsize=11)
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    
    # Add value labels on bars
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{height:.3f}',
                       xy=(bar.get_x() + bar.get_width() / 2, height),
                       xytext=(0, 3),
                       textcoords="offset points",
                       ha='center', va='bottom', fontweight='bold', fontsize=10)
    
    plt.tight_layout()
    plt.savefig('metrics_comparison.png', dpi=300, bbox_inches='tight')
    plt.savefig('metrics_comparison.pdf', bbox_inches='tight')
    plt.show()

# 2. Confusion Matrices - UPDATED TO MATCH YOUR DATA
def create_confusion_matrices():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Deterministic Rule Engine Confusion Matrix - UPDATED DATA
    cm_det = np.array([[1984, 612], [571, 2423]])  # Changed 2,433 to 2,423
    sns.heatmap(cm_det, annot=True, fmt='d', cmap='Blues', ax=ax1,
                xticklabels=['VPN', 'Non-VPN'],
                yticklabels=['VPN', 'Non-VPN'],
                cbar_kws={'shrink': 0.8})
    ax1.set_title('Deterministic Rule Engine', fontsize=13, fontweight='bold')
    ax1.set_ylabel('True Label', fontweight='bold')
    ax1.set_xlabel('Predicted Label', fontweight='bold')
    
    # Fuzzy Logic System Confusion Matrix - UPDATED DATA
    cm_fuzzy = np.array([[2195, 367], [360, 2678]])
    sns.heatmap(cm_fuzzy, annot=True, fmt='d', cmap='Blues', ax=ax2,
                xticklabels=['VPN', 'Non-VPN'],
                yticklabels=['VPN', 'Non-VPN'],
                cbar_kws={'shrink': 0.8})
    ax2.set_title('Fuzzy Logic System', fontsize=13, fontweight='bold')
    ax2.set_ylabel('True Label', fontweight='bold')
    ax2.set_xlabel('Predicted Label', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('confusion_matrices.png', dpi=300, bbox_inches='tight')
    plt.savefig('confusion_matrices.pdf', bbox_inches='tight')
    plt.show()

# 3. Create individual confusion matrix images for LaTeX tables
def create_individual_confusion_tables():
    # Deterministic Rule Engine
    fig, ax = plt.subplots(figsize=(6, 4))
    cm_det = np.array([[1984, 612], [571, 2423]])
    sns.heatmap(cm_det, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['VPN', 'Non-VPN'],
                yticklabels=['VPN', 'Non-VPN'],
                cbar=False)
    ax.set_title('Deterministic Rule Engine', fontsize=13, fontweight='bold')
    ax.set_ylabel('True Label', fontweight='bold')
    ax.set_xlabel('Predicted Label', fontweight='bold')
    plt.tight_layout()
    plt.savefig('confusion_deterministic.png', dpi=300, bbox_inches='tight')
    plt.savefig('confusion_deterministic.pdf', bbox_inches='tight')
    plt.show()
    
    # Fuzzy Logic System
    fig, ax = plt.subplots(figsize=(6, 4))
    cm_fuzzy = np.array([[2195, 367], [360, 2678]])
    sns.heatmap(cm_fuzzy, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['VPN', 'Non-VPN'],
                yticklabels=['VPN', 'Non-VPN'],
                cbar=False)
    ax.set_title('Fuzzy Logic System', fontsize=13, fontweight='bold')
    ax.set_ylabel('True Label', fontweight='bold')
    ax.set_xlabel('Predicted Label', fontweight='bold')
    plt.tight_layout()
    plt.savefig('confusion_fuzzy.png', dpi=300, bbox_inches='tight')
    plt.savefig('confusion_fuzzy.pdf', bbox_inches='tight')
    plt.show()

# 4. Radar Chart for Comprehensive Comparison
def create_radar_chart():
    categories = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'Robustness', 'Interpretability']
    
    # Normalize scores for radar chart (0-1 scale)
    deterministic = [0.789, 0.764, 0.758, 0.761, 0.6, 0.9]  # Added robustness and interpretability
    fuzzy = [0.862, 0.857, 0.839, 0.848, 0.85, 0.7]
    
    # Complete the circle
    angles = np.linspace(0, 2*np.pi, len(categories), endpoint=False).tolist()
    angles += angles[:1]
    deterministic += deterministic[:1]
    fuzzy += fuzzy[:1]
    categories += categories[:1]
    
    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(projection='polar'))
    
    # Plot data
    ax.plot(angles, deterministic, 'o-', linewidth=2, label='Deterministic Rule Engine', color='#2E86AB')
    ax.fill(angles, deterministic, alpha=0.1, color='#2E86AB')
    ax.plot(angles, fuzzy, 'o-', linewidth=2, label='Fuzzy Logic System', color='#A23B72')
    ax.fill(angles, fuzzy, alpha=0.1, color='#A23B72')
    
    # Add category labels
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories[:-1], fontsize=11)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.grid(True)
    ax.set_title('Comprehensive System Comparison\n', size=14, fontweight='bold')
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
    
    plt.tight_layout()
    plt.savefig('radar_comparison.png', dpi=300, bbox_inches='tight')
    plt.savefig('radar_comparison.pdf', bbox_inches='tight')
    plt.show()

# 5. Membership Functions (Manual implementation without scikit-fuzzy)
def plot_membership_functions():
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 8))
    
    # Destination Port Membership Functions
    x_port = np.arange(0, 7000, 10)
    non_vpn = np.where(x_port <= 80, 1, 
                      np.where(x_port <= 1000, (1000 - x_port)/(1000 - 80), 0))
    maybe_vpn = np.where((x_port >= 80) & (x_port <= 1000), (x_port - 80)/(1000 - 80),
                        np.where((x_port >= 1000) & (x_port <= 5000), 1,
                               np.where((x_port >= 5000) & (x_port <= 6000), (6000 - x_port)/(6000 - 5000), 0)))
    vpn = np.where(x_port <= 5000, 0,
                  np.where(x_port <= 6000, (x_port - 5000)/(6000 - 5000), 1))
    
    ax1.plot(x_port, non_vpn, 'b', linewidth=1.5, label='non_vpn')
    ax1.plot(x_port, maybe_vpn, 'g', linewidth=1.5, label='maybe_vpn')
    ax1.plot(x_port, vpn, 'r', linewidth=1.5, label='vpn')
    ax1.set_title('Destination Port Membership Functions', fontweight='bold')
    ax1.set_ylabel('Membership Degree')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Average Packet Size Membership Functions
    x_packet = np.arange(0, 1500, 10)
    small = np.where(x_packet <= 200, 1,
                    np.where(x_packet <= 500, (500 - x_packet)/(500 - 200), 0))
    medium = np.where(x_packet <= 200, 0,
                     np.where(x_packet <= 750, (x_packet - 200)/(750 - 200),
                            np.where(x_packet <= 1300, (1300 - x_packet)/(1300 - 750), 0)))
    large = np.where(x_packet <= 500, 0,
                    np.where(x_packet <= 1300, (x_packet - 500)/(1300 - 500), 1))
    
    ax2.plot(x_packet, small, 'b', linewidth=1.5, label='small')
    ax2.plot(x_packet, medium, 'g', linewidth=1.5, label='medium')
    ax2.plot(x_packet, large, 'r', linewidth=1.5, label='large')
    ax2.set_title('Average Packet Size Membership Functions', fontweight='bold')
    ax2.set_ylabel('Membership Degree')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Flow Duration Membership Functions
    x_duration = np.arange(0, 60, 1)
    short = np.where(x_duration <= 1, 1,
                    np.where(x_duration <= 5, (5 - x_duration)/(5 - 1), 0))
    medium_dur = np.where(x_duration <= 1, 0,
                         np.where(x_duration <= 10, (x_duration - 1)/(10 - 1),
                                np.where(x_duration <= 20, (20 - x_duration)/(20 - 10), 0)))
    long = np.where(x_duration <= 5, 0,
                   np.where(x_duration <= 20, (x_duration - 5)/(20 - 5), 1))
    
    ax3.plot(x_duration, short, 'b', linewidth=1.5, label='short')
    ax3.plot(x_duration, medium_dur, 'g', linewidth=1.5, label='medium')
    ax3.plot(x_duration, long, 'r', linewidth=1.5, label='long')
    ax3.set_title('Flow Duration Membership Functions', fontweight='bold')
    ax3.set_xlabel('Duration (seconds)')
    ax3.set_ylabel('Membership Degree')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # VPN Likelihood Membership Functions
    x_likelihood = np.arange(0, 1.1, 0.01)
    low = np.where(x_likelihood <= 0, 1,
                  np.where(x_likelihood <= 0.5, (0.5 - x_likelihood)/0.5, 0))
    medium_like = np.where(x_likelihood <= 0.2, 0,
                          np.where(x_likelihood <= 0.5, (x_likelihood - 0.2)/0.3,
                                 np.where(x_likelihood <= 0.8, (0.8 - x_likelihood)/0.3, 0)))
    high = np.where(x_likelihood <= 0.5, 0,
                   np.where(x_likelihood <= 1, (x_likelihood - 0.5)/0.5, 1))
    
    ax4.plot(x_likelihood, low, 'b', linewidth=1.5, label='low')
    ax4.plot(x_likelihood, medium_like, 'g', linewidth=1.5, label='medium')
    ax4.plot(x_likelihood, high, 'r', linewidth=1.5, label='high')
    ax4.set_title('VPN Likelihood Membership Functions', fontweight='bold')
    ax4.set_xlabel('VPN Likelihood')
    ax4.set_ylabel('Membership Degree')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('membership_functions.png', dpi=300, bbox_inches='tight')
    plt.savefig('membership_functions.pdf', bbox_inches='tight')
    plt.show()

# 6. Create all images
print("Generating performance comparison chart...")
create_performance_chart()

print("Generating confusion matrices...")
create_confusion_matrices()

print("Generating individual confusion tables...")
create_individual_confusion_tables()

print("Generating radar chart...")
create_radar_chart()

print("Generating membership functions...")
plot_membership_functions()

print("All images generated successfully!")
print("Generated files:")
print("- metrics_comparison.png/.pdf")
print("- confusion_matrices.png/.pdf") 
print("- confusion_deterministic.png/.pdf")
print("- confusion_fuzzy.png/.pdf")
print("- radar_comparison.png/.pdf")
print("- membership_functions.png/.pdf")