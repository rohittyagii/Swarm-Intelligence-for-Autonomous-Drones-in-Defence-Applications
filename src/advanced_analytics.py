import pandas as pd
import numpy as np
import scipy.stats as stats
import matplotlib.pyplot as plt
from pathlib import Path

# Paths
DATA_DIR = Path("data")
RAW_DATA_FILE = DATA_DIR / "metrics_raw.csv"
FIGURES_DIR = Path("figures")
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

def run_analytics():
    print("Loading raw metrics data...")
    df = pd.read_csv(RAW_DATA_FILE)

    # ANOVA test for Task Completion Time across Swarm Sizes
    print("\n--- ANOVA: Task Completion Time by Swarm Size ---")
    tct_groups = [df[df['swarm_size'] == sz]['task_completion_time_s'].values for sz in df['swarm_size'].unique()]
    f_stat_tct, p_val_tct = stats.f_oneway(*tct_groups)
    print(f"F-statistic: {f_stat_tct:.4f}")
    print(f"p-value: {p_val_tct:.4e}")

    # ANOVA test for Packet Loss across Jamming Levels
    print("\n--- ANOVA: Packet Loss by Jamming Level ---")
    pkt_groups = [df[df['jamming'] == jm]['avg_packet_loss_pct'].values for jm in df['jamming'].unique()]
    f_stat_pkt, p_val_pkt = stats.f_oneway(*pkt_groups)
    print(f"F-statistic: {f_stat_pkt:.4f}")
    print(f"p-value: {p_val_pkt:.4e}")

    # Means and standard deviations for reporting
    print("\n--- Summary Statistics (Mean +/- SD) ---")
    tct_stats = df.groupby('swarm_size')['task_completion_time_s'].agg(['mean', 'std'])
    print("TCT by Swarm Size:")
    print(tct_stats)

    pkt_stats = df.groupby('jamming')['avg_packet_loss_pct'].agg(['mean', 'std'])
    print("\nPacket Loss by Jamming:")
    print(pkt_stats)
    
    with open(DATA_DIR / "anova_results.txt", "w") as f:
        f.write(f"TCT ANOVA p-value: {p_val_tct:.4e}\n")
        f.write(f"TCT F-stat: {f_stat_tct:.4f}\n")
        f.write(f"Packet Loss ANOVA p-value: {p_val_pkt:.4e}\n")
        f.write(f"Packet Loss F-stat: {f_stat_pkt:.4f}\n")
        f.write("\nTCT Stats:\n")
        f.write(tct_stats.to_string())
        f.write("\n\nPacket Loss Stats:\n")
        f.write(pkt_stats.to_string())

    # Plot 1: Energy Consumption vs. Swarm Scale
    plt.figure(figsize=(6, 4))
    
    # Calculate means and std devs manually for the plot
    means = df.groupby(['swarm_size', 'complexity'])['avg_energy_consumed'].mean().unstack()
    stds = df.groupby(['swarm_size', 'complexity'])['avg_energy_consumed'].std().unstack()
    
    colors = ['blue', 'orange', 'green']
    for i, col in enumerate(means.columns):
        plt.errorbar(means.index, means[col], yerr=stds[col], label=f'complexity={col}', marker='o', capsize=5, color=colors[i % len(colors)])
        
    plt.title('Energy Consumption vs. Swarm Scale')
    plt.xlabel('Swarm Size (N)')
    plt.ylabel('Average Energy Consumed')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "energy_vs_scale.pdf")
    plt.close()

    # Plot 2: Swarm Coherence Decay under Byzantine Injection
    plt.figure(figsize=(6, 4))
    
    # Create boxplot manually or using pandas boxplot
    df.boxplot(column='swarm_coherence', by=['jamming', 'swarm_size'], figsize=(8, 5))
    
    plt.title('Swarm Coherence Decay (5% Byzantine Fault)')
    plt.suptitle('') # Remove default pandas subtitle
    plt.xlabel('(EW Jamming Intensity, Swarm Size)')
    plt.ylabel('Swarm Coherence Index')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "byzantine_coherence_decay.pdf")
    plt.close()

    print("\nGenerated plots in figures/ directory.")

if __name__ == "__main__":
    run_analytics()
