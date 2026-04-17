import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import find_peaks
import os

# ==============================================================================
#                     PUBLICATION PLOT STYLING (Native Matplotlib)
# ==============================================================================
# 1. Native Elsevier-Style Formatting
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 10,           
    "axes.labelsize": 11,      
    "axes.titlesize": 11,      
    "legend.fontsize": 9,
    "figure.dpi": 600,         
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
    "axes.linewidth": 1.0,
    "xtick.major.width": 1.0,
    "ytick.major.width": 1.0,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,         
    "ytick.right": True,
})

# 2. Manual Colorblind-Safe Palette (Okabe-Ito standard)
COLOR_DATA = "#0072B2"  # Blue
COLOR_BG = "#009E73"    # Bluish Green
COLOR_PEAK = "#D55E00"  # Vermillion (Red-Orange)

# 3. Figure Sizes (Adjusted for WIDER aspect ratio)
# Set main timeline to an ultra-wide 10 inches
FIG_WIDTH_IN = 10.0   
FIG_HEIGHT_IN = 3.5   

# ==============================================================================
#                     USER SETTINGS
# ==============================================================================
FILE_PATH = "MANGO LEAF FILAMENT LAMP 1 29 OCTOBER PART 1.txt"
TIME_UNIT_S = 80.955e-12
BIN_SIZE_S = 0.5

# --- PLOTTING & BACKGROUND WINDOWS ---
PRE_PEAK_PLOT_S = 12.0     # Time to show BEFORE the peak
POST_PEAK_PLOT_S = 100.0    # Time to show AFTER the peak
BG_CALC_START_S = 45.0     # Background calculation start (relative to peak)
BG_CALC_END_S = 95.0       # Background calculation end (relative to peak)

# --- PEAK FINDING ---
PEAK_PROMINENCE = 30
MIN_PEAK_DISTANCE_S = 50

OUTPUT_FOLDER_SUFFIX = "_Elsevier_Publication_Wide"

# ==============================================================================
# --- HELPER FUNCTIONS ---
# ==============================================================================
def process_raw_file_to_df(file_path, time_unit, bin_size):
    try:
        raw_ticks = np.loadtxt(file_path, delimiter=';', usecols=0, comments='#')
        arrival_times_s = raw_ticks * time_unit
    except Exception as e:
        print(f"Error reading file: {e}")
        return None
    if arrival_times_s.size == 0: return None
    max_time = np.max(arrival_times_s)
    bins = np.arange(0, max_time + bin_size, bin_size)
    counts, _ = np.histogram(arrival_times_s, bins=bins)
    time_s = (bins[:-1] + bins[1:]) / 2
    return pd.DataFrame({"time": time_s, "counts": counts})

def export_elsevier_formats(fig, output_dir, base_name):
    """Saves the figure in both Vector PDF and 600 DPI TIFF formats."""
    pdf_path = os.path.join(output_dir, f"{base_name}.pdf")
    fig.savefig(pdf_path, format='pdf', dpi=600)
    
    tiff_path = os.path.join(output_dir, f"{base_name}.tiff")
    fig.savefig(tiff_path, format='tiff', dpi=600, pil_kwargs={"compression": "tiff_lzw"})

def plot_complete_raw_data(counts_df, output_dir, base_name):
    # Using the ultra-wide aspect ratio for the main timeline
    fig, ax = plt.subplots(figsize=(FIG_WIDTH_IN, FIG_HEIGHT_IN))
    
    ax.plot(counts_df['time'], counts_df['counts'], color=COLOR_DATA, lw=1, alpha=0.8)
    
    ax.set_xlabel('Total Time (s)')
    ax.set_ylabel(f'Photon Counts (per {BIN_SIZE_S} s bin)')
    ax.set_title('Complete Raw Luminescence Time Series', loc='left', fontweight='bold')
    
    export_elsevier_formats(fig, output_dir, f"{base_name}_FullRawData")
    plt.close()

# ==============================================================================
# --- MAIN EXECUTION ---
# ==============================================================================
def main():
    print("Processing file...")
    counts_df = process_raw_file_to_df(FILE_PATH, TIME_UNIT_S, BIN_SIZE_S)
    if counts_df is None: return

    base_name = os.path.splitext(FILE_PATH)[0]
    output_dir = f"{base_name}{OUTPUT_FOLDER_SUFFIX}"
    os.makedirs(output_dir, exist_ok=True)
    
    # Plot the full unchopped time series
    plot_complete_raw_data(counts_df, output_dir, base_name)
    
    # Find Peaks
    distance_points = int(MIN_PEAK_DISTANCE_S / BIN_SIZE_S)
    peaks, _ = find_peaks(counts_df["counts"], prominence=PEAK_PROMINENCE, distance=distance_points)
    if not peaks.any(): 
        print("No peaks found.")
        return
    
    all_counts = counts_df['counts'].values
    results_list = []

    # Chop and Analyze each peak
    for i, peak_idx in enumerate(peaks):
        rep_num = i + 1
        peak_time = counts_df["time"].iloc[peak_idx]

        # --- Calculate Background Metrics (30-40s post-peak) ---
        bg_start_idx = peak_idx + int(BG_CALC_START_S / BIN_SIZE_S)
        bg_end_idx = peak_idx + int(BG_CALC_END_S / BIN_SIZE_S)
        
        if bg_start_idx < len(all_counts):
            actual_bg_end = min(bg_end_idx, len(all_counts))
            bg_data = all_counts[bg_start_idx:actual_bg_end]
            if len(bg_data) > 0:
                C0_mean = np.mean(bg_data)
                C0_std = np.std(bg_data)
            else:
                C0_mean, C0_std = np.median(all_counts), 0.0
        else:
            C0_mean, C0_std = np.median(all_counts), 0.0

        results_list.append({
            "Repetition": rep_num,
            "Peak_Time_s": peak_time,
            "BG_Mean_cps": C0_mean,
            "BG_Std_cps": C0_std
        })

        # --- Extract Window for Plotting (-12s to +45s) ---
        start_idx = max(0, peak_idx - int(PRE_PEAK_PLOT_S / BIN_SIZE_S))
        end_idx = min(len(all_counts), peak_idx + int(POST_PEAK_PLOT_S / BIN_SIZE_S))
        
        t_slice = counts_df["time"].iloc[start_idx:end_idx].values
        y_slice = counts_df["counts"].iloc[start_idx:end_idx].values
        
        # Center time so t=0 is the exact peak
        t_relative = t_slice - peak_time

        # --- Plot the Isolated Peak ---
        # Changed to 7.48 inches wide (Elsevier max 2-column width) to stretch the single peaks
        fig, ax = plt.subplots(figsize=(7.48, 3.5)) 
        
        # Line + Scatter for Raw Data
        ax.plot(t_relative, y_slice, color=COLOR_DATA, lw=1, alpha=0.4, zorder=1)
        ax.scatter(t_relative, y_slice, facecolors='none', edgecolors=COLOR_DATA, s=15, label=f'Raw Data (Rep {rep_num})', zorder=2)

        # Highlight Background Region
        ax.axvspan(BG_CALC_START_S, BG_CALC_END_S, color=COLOR_BG, alpha=0.15, label='BG Window')
        
        # Baseline mean and standard deviation
        ax.axhline(y=C0_mean, color=COLOR_BG, linestyle='--', linewidth=1.5, 
                   label=f'BG: {C0_mean:.1f} $\\pm$ {C0_std:.1f} cps', zorder=0)

        # Mark t=0 (Peak)
        ax.axvline(x=0, color=COLOR_PEAK, linestyle=':', alpha=0.8, label='Peak')

        ax.set_xlabel('Relative Time from Peak (s)')
        ax.set_ylabel(f'Photon Counts (per {BIN_SIZE_S} s bin)')
        ax.set_title(f'Isolated Raw Data & Baseline (Rep {rep_num})', loc='left', fontweight='bold')
        
        ax.legend(frameon=True, fancybox=False, edgecolor='black', loc='upper right')
        
        # Export as TIFF and PDF
        export_elsevier_formats(fig, output_dir, f"{base_name}_Rep{rep_num}_RawData")
        plt.close()

    # Save numeric background results to a quick CSV
    if results_list:
        pd.DataFrame(results_list).to_csv(os.path.join(output_dir, f"{base_name}_Background_Stats.csv"), index=False)
        
    print(f"Successfully processed {len(results_list)} peaks.")
    print(f"Plots (600 DPI TIFF & PDF) and Background Stats saved to: {output_dir}")

if __name__ == "__main__":
    main()