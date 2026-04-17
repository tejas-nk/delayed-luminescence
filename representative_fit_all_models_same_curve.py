import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit
from scipy.signal import find_peaks
import os

# ==============================================================================
#                     PUBLICATION PLOT STYLING (Native Elsevier, Larger Font)
# ==============================================================================
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 12,           # Increased base font
    "axes.labelsize": 14,      # Increased axes labels
    "axes.titlesize": 14,      # Increased titles
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 11,     # Increased legend
    "figure.dpi": 600,         
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
    "axes.linewidth": 1.2,
    "xtick.major.width": 1.2,
    "ytick.major.width": 1.2,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,         
    "ytick.right": True,
})

# ==============================================================================
#                     USER SETTINGS
# ==============================================================================
FILE_PATH = "MANGO LEAF FILAMENT LAMP 1 29 OCTOBER PART 1.txt"
TIME_UNIT_S = 80.955e-12
BIN_SIZE_S = 0.5

# --- MODEL PARAMETERS & BOUNDS ---
TAU_SINGLE_BOUNDS_S = (1.0, 30.0) 
TAU_HYPERBOLIC_BOUNDS_S = (0.1, 50.0) 
BETA_BOUNDS = (0.01, 5.0)            
TAU_BI_BOUNDS_S = (0.1, 150.0)
ALPHA_BOUNDS = (0.01, 5.0)

# --- PEAK FINDING & DATA SELECTION ---
PEAK_PROMINENCE = 30
MIN_PEAK_DISTANCE_S = 50
ARTIFACT_SEARCH_DURATION_S = 25
SLOPE_THRESHOLD_RATIO = 0.05
FALLBACK_SKIP_POINTS = 10
PEAK_BUFFER_POINTS = 3
FIT_DURATION_S = 150  # <-- RESTORED TO 150 SECONDS
MIN_R_SQUARED = 0.80

OUTPUT_FOLDER_SUFFIX = "_Elsevier_Rep_Fit_Only"

MANUAL_OVERRIDES = {}

# ==============================================================================
# --- MODEL DEFINITIONS ---
def single_exponential_decay(t, A, tau, C):
    return A * np.exp(-t / tau) + C

def hyperbolic_decay(t, A, tau, beta, C):
    return A / (1 + t / tau) ** beta + C

def bi_exponential_decay(t, A1, tau1, A2, tau2, C):
    return A1 * np.exp(-t / tau1) + A2 * np.exp(-t / tau2) + C

def power_exp_decay(t, A_pow, alpha, A_exp, tau, C):
    return A_pow * (t + 1e-3)**(-alpha) + A_exp * np.exp(-t / tau) + C

# --- HELPER FUNCTIONS ---
def calculate_aic_bic(rss, n, k):
    if rss <= 0: return np.inf, np.inf 
    log_likelihood_term = n * np.log(rss / n)
    aic = log_likelihood_term + 2 * k
    bic = log_likelihood_term + k * np.log(n)
    return aic, bic

def calculate_r_squared(y_data, y_fit):
    residuals = y_data - y_fit
    ss_res = np.sum(residuals**2)
    ss_tot = np.sum((y_data - np.mean(y_data))**2)
    if ss_tot == 0: return 1.0
    return 1 - (ss_res / ss_tot)

def find_decay_start_index(counts, peak_idx, search_points, threshold_ratio, fallback):
    try:
        search_window = counts[peak_idx : peak_idx + search_points]
        if len(search_window) < 3: return peak_idx + fallback
        deriv = np.diff(search_window)
        steepest_drop = np.min(deriv)
        if steepest_drop >= 0: return peak_idx + fallback
        slope_threshold = steepest_drop * threshold_ratio
        for i in range(np.argmin(deriv), len(deriv)):
            if deriv[i] > slope_threshold:
                return peak_idx + i + 1
        return peak_idx + fallback
    except Exception:
        return peak_idx + fallback

def process_raw_file_to_df(file_path, time_unit, bin_size):
    try:
        raw_ticks = np.loadtxt(file_path, delimiter=';', usecols=0, comments='#')
        arrival_times_s = raw_ticks * time_unit
    except Exception as e:
        print(f"❌ Error reading file: {e}")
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

# ==============================================================================
# --- PAPER-READY OUTPUT FUNCTIONS ---
# ==============================================================================

# FIGURE 1: Representative Curve Fit (with excluded data region shown)
def create_example_high_r2_plot(fit_data_list, output_dir, base_name):
    # Select the fit with the highest R2 for the Bi-Exponential model as the representative
    best_fit = max(fit_data_list, key=lambda x: x['R2_Bi'])
    pd_dict = best_fit['plot_data']
    
    t_full = pd_dict['t_full']
    y_full = pd_dict['y_full']
    t_fit = pd_dict['t_fit']
    
    # 7.48 inches is Elsevier's standard double-column width
    fig, ax = plt.subplots(figsize=(7.48, 4.5))
    
    # Plot excluded raw data (before fit start)
    excluded_mask = t_full < 0
    ax.scatter(t_full[excluded_mask], y_full[excluded_mask], facecolors='#D55E00', edgecolors='none', 
               s=25, label='Excluded (Artifact/Buffer)', zorder=2, alpha=0.8)
    
    # Plot fitted raw data
    ax.scatter(t_full[~excluded_mask], y_full[~excluded_mask], facecolors='none', edgecolors='#555555', 
               s=20, label='Fitted Raw Data', zorder=1)
    
    # Plot fits
    ax.plot(t_fit, pd_dict['y_calc_mono'], label=f'Mono ($R^2$={best_fit["R2_Mono"]:.3f})', lw=2, zorder=3)
    ax.plot(t_fit, pd_dict['y_calc_hyp'], label=f'Hyp ($R^2$={best_fit["R2_Hyp"]:.3f})', lw=2, zorder=4)
    ax.plot(t_fit, pd_dict['y_calc_bi'], label=f'Bi-Exp ($R^2$={best_fit["R2_Bi"]:.3f})', lw=2, zorder=5)
    ax.plot(t_fit, pd_dict['y_calc_pe'], label=f'Pow-Exp ($R^2$={best_fit["R2_PowExp"]:.3f})', lw=2, zorder=6)
    
    ax.axvline(x=0, color='black', linestyle='--', alpha=0.5, label='Fit Start ($t=0$)')
    
    ax.set_xlabel('Relative Time (s)')
    ax.set_ylabel(f'Photon Counts (per {BIN_SIZE_S} s bin)')
    ax.set_title(f'Representative Fit & Exclusion Buffer (Rep {best_fit["Rep_Num"]})', loc='left', fontweight='bold')
    ax.legend(frameon=True, fancybox=False, edgecolor='black', loc='upper right')
    
    plt.tight_layout()
    
    # Export using Elsevier standard formats
    export_elsevier_formats(fig, output_dir, f"{base_name}_Representative_Fit")
    plt.close()

# ==============================================================================
# --- MAIN EXECUTION ---
# ==============================================================================
def main():
    counts_df = process_raw_file_to_df(FILE_PATH, TIME_UNIT_S, BIN_SIZE_S)
    if counts_df is None: return

    base_name = os.path.splitext(FILE_PATH)[0]
    output_dir = f"{base_name}{OUTPUT_FOLDER_SUFFIX}"
    os.makedirs(output_dir, exist_ok=True)
    
    distance_points = int(MIN_PEAK_DISTANCE_S / BIN_SIZE_S)
    peaks, _ = find_peaks(counts_df["counts"], prominence=PEAK_PROMINENCE, distance=distance_points)
    
    if not peaks.any(): return
    successful_fits = []
    all_counts = counts_df['counts'].values
    background_level = np.median(all_counts)

    for i, peak_idx in enumerate(peaks):
        rep_num = i + 1
        search_points = int(ARTIFACT_SEARCH_DURATION_S / BIN_SIZE_S)
        fit_start_idx = find_decay_start_index(all_counts, peak_idx, search_points, SLOPE_THRESHOLD_RATIO, FALLBACK_SKIP_POINTS)
        fit_duration_points = int(FIT_DURATION_S / BIN_SIZE_S)
        fit_end_idx = min(fit_start_idx + fit_duration_points, len(all_counts) - 1)
        
        if i + 1 < len(peaks):
            next_peak_idx = peaks[i + 1]
            if fit_end_idx >= (next_peak_idx - PEAK_BUFFER_POINTS):
                fit_end_idx = next_peak_idx - (PEAK_BUFFER_POINTS + 1)

        if MANUAL_OVERRIDES.get(rep_num, {}).get('skip', False): continue
        if fit_end_idx - fit_start_idx < 10: continue

        # Extract data strictly for fitting
        t_data = counts_df["time"].iloc[fit_start_idx:fit_end_idx].values
        y_data = counts_df["counts"].iloc[fit_start_idx:fit_end_idx].values
        t_fit = t_data - t_data[0]
        
        # Extract broader data including the excluded "buffer" area for the plot
        extended_start = max(0, peak_idx - 5)
        t_full_raw = counts_df["time"].iloc[extended_start:fit_end_idx].values
        t_full_aligned = t_full_raw - t_data[0] # Aligns 0 to the start of the fit
        y_full = counts_df["counts"].iloc[extended_start:fit_end_idx].values
        
        C0 = background_level
        A_guess = max(y_data[0] - C0, 1.0)
        n_points = len(y_data)

        fit_res = {"Rep_Num": rep_num}
        valid = {"mono": False, "hyp": False, "bi": False, "powexp": False}

        try: # Mono
            popt_s, _ = curve_fit(single_exponential_decay, t_fit, y_data, p0=[A_guess, 8.0, C0], bounds=([0, TAU_SINGLE_BOUNDS_S[0], 0], [np.inf, TAU_SINGLE_BOUNDS_S[1], np.inf]))
            y_calc_s = single_exponential_decay(t_fit, *popt_s)
            r2_s = calculate_r_squared(y_data, y_calc_s)
            aic_s, _ = calculate_aic_bic(np.sum((y_data - y_calc_s)**2), n_points, 3) 
            if r2_s >= MIN_R_SQUARED:
                fit_res.update({"Tau_Mono": popt_s[1], "R2_Mono": r2_s, "AIC_Mono": aic_s})
                valid["mono"] = True
        except: pass

        try: # Hyp
            popt_h, _ = curve_fit(hyperbolic_decay, t_fit, y_data, p0=[A_guess, 8.0, 1.0, C0], bounds=([0, TAU_HYPERBOLIC_BOUNDS_S[0], BETA_BOUNDS[0], 0], [np.inf, TAU_HYPERBOLIC_BOUNDS_S[1], BETA_BOUNDS[1], np.inf]))
            y_calc_h = hyperbolic_decay(t_fit, *popt_h)
            r2_h = calculate_r_squared(y_data, y_calc_h)
            aic_h, _ = calculate_aic_bic(np.sum((y_data - y_calc_h)**2), n_points, 4)
            if r2_h >= MIN_R_SQUARED:
                fit_res.update({"Tau_Hyp": popt_h[1], "Beta_Hyp": popt_h[2], "R2_Hyp": r2_h, "AIC_Hyp": aic_h})
                valid["hyp"] = True
        except: pass

        try: # Bi
            popt_bi, _ = curve_fit(bi_exponential_decay, t_fit, y_data, p0=[A_guess/2, 2.0, A_guess/2, 15.0, C0], bounds=([0, TAU_BI_BOUNDS_S[0], 0, TAU_BI_BOUNDS_S[0], 0], [np.inf, TAU_BI_BOUNDS_S[1], np.inf, TAU_BI_BOUNDS_S[1], np.inf]))
            y_calc_bi = bi_exponential_decay(t_fit, *popt_bi)
            r2_bi = calculate_r_squared(y_data, y_calc_bi)
            aic_bi, _ = calculate_aic_bic(np.sum((y_data - y_calc_bi)**2), n_points, 5)
            if r2_bi >= MIN_R_SQUARED:
                fit_res.update({"A1_Bi": popt_bi[0], "Tau1_Bi": popt_bi[1], "A2_Bi": popt_bi[2], "Tau2_Bi": popt_bi[3], "R2_Bi": r2_bi, "AIC_Bi": aic_bi})
                valid["bi"] = True
        except: pass

        try: # PowExp
            popt_pe, _ = curve_fit(power_exp_decay, t_fit, y_data, p0=[A_guess/2, 1.0, A_guess/2, 10.0, C0], bounds=([0, ALPHA_BOUNDS[0], 0, 0.1, 0], [np.inf, ALPHA_BOUNDS[1], np.inf, 150.0, np.inf]))
            y_calc_pe = power_exp_decay(t_fit, *popt_pe)
            r2_pe = calculate_r_squared(y_data, y_calc_pe)
            aic_pe, _ = calculate_aic_bic(np.sum((y_data - y_calc_pe)**2), n_points, 5)
            if r2_pe >= MIN_R_SQUARED:
                fit_res.update({"A_pow_PowExp": popt_pe[0], "Alpha_PowExp": popt_pe[1], "A_exp_PowExp": popt_pe[2], "Tau_PowExp": popt_pe[3], "R2_PowExp": r2_pe, "AIC_PowExp": aic_pe})
                valid["powexp"] = True
        except: pass

        if all(valid.values()): 
            fit_res["plot_data"] = {
                "t_full": t_full_aligned,
                "y_full": y_full,
                "t_fit": t_fit,
                "y_calc_mono": y_calc_s,
                "y_calc_hyp": y_calc_h,
                "y_calc_bi": y_calc_bi,
                "y_calc_pe": y_calc_pe
            }
            successful_fits.append(fit_res)

    if successful_fits:
        create_example_high_r2_plot(successful_fits, output_dir, base_name)
        print(f"\n✅ Saved Elsevier-Ready Representative Plot (PDF & TIFF) to: {output_dir}")

if __name__ == "__main__":
    main()