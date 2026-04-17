import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit
from scipy.signal import find_peaks
import os

# ==============================================================================
#                     PUBLICATION PLOT STYLING (Native Elsevier)
# ==============================================================================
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
FIT_DURATION_S = 150 
MIN_R_SQUARED = 0.80

OUTPUT_FOLDER_SUFFIX = "_Elsevier_Multi_Fits"

# --- MANUAL OVERRIDE SYSTEM ---
MANUAL_OVERRIDES = {
    # 7: {'skip': True},
}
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

# --- PAPER-READY OUTPUT FUNCTIONS ---
def create_multipanel_figure(all_fit_data, output_dir, base_name):
    """Generates a 2x2 publication-ready figure saving to PDF and TIFF."""
    # 7.48 inches is the Elsevier maximum 2-column figure width
    fig, axs = plt.subplots(2, 2, figsize=(7.48, 6.0))
    t_axis = np.linspace(0, 100, 400)
    
    cmap_mono = plt.cm.get_cmap('viridis', len(all_fit_data))
    cmap_hyp = plt.cm.get_cmap('plasma', len(all_fit_data))
    cmap_bi = plt.cm.get_cmap('inferno', len(all_fit_data))
    cmap_pow = plt.cm.get_cmap('magma', len(all_fit_data))

    for j, fit in enumerate(all_fit_data):
        # Mono
        y_mono = np.exp(-t_axis / fit["Tau_Mono"])
        axs[0, 0].plot(t_axis, y_mono, color=cmap_mono(j), lw=1.2, alpha=0.7)
        # Hyp
        y_hyp = 1 / (1 + t_axis / fit["Tau_Hyp"]) ** fit["Beta_Hyp"]
        axs[0, 1].plot(t_axis, y_hyp, color=cmap_hyp(j), lw=1.2, alpha=0.7)
        # Bi
        y_bi = fit["A1_Bi"] * np.exp(-t_axis / fit["Tau1_Bi"]) + fit["A2_Bi"] * np.exp(-t_axis / fit["Tau2_Bi"])
        y_bi_norm = y_bi / y_bi[0] if y_bi[0] != 0 else y_bi
        axs[1, 0].plot(t_axis, y_bi_norm, color=cmap_bi(j), lw=1.2, alpha=0.7)
        # PowExp
        y_pe = fit["A_pow_PowExp"] * (t_axis + 1e-3)**(-fit["Alpha_PowExp"]) + fit["A_exp_PowExp"] * np.exp(-t_axis / fit["Tau_PowExp"])
        y_pe_norm = y_pe / y_pe[0] if y_pe[0] != 0 else y_pe
        axs[1, 1].plot(t_axis, y_pe_norm, color=cmap_pow(j), lw=1.2, alpha=0.7)

    titles = [
        "(a) Mono-Exponential", "(b) Hyperbolic", 
        "(c) Bi-Exponential", "(d) Power Law + Exponential"
    ]
    
    for ax, title in zip(axs.flat, titles):
        ax.set_title(title, loc='left', fontweight='bold')
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Normalized Intensity")

    plt.tight_layout()
    # Save as Vector PDF and 600DPI LZW TIFF
    export_elsevier_formats(fig, output_dir, f"{base_name}_Multipanel_Fits")
    plt.close()

def generate_latex_table(df, output_dir, base_name):
    """Generates a ready-to-use LaTeX table with model comparison statistics."""
    counts = df['Best_Model_AIC'].value_counts()
    n_total = len(df)
    
    models = ['Mono-Exponential', 'Hyperbolic', 'Bi-Exponential', 'Power-Exp']
    r2_cols = ['R2_Mono', 'R2_Hyp', 'R2_Bi', 'R2_PowExp']
    aic_cols = ['AIC_Mono', 'AIC_Hyp', 'AIC_Bi', 'AIC_PowExp']
    
    latex_str = "\\begin{table}[htpb]\n\\centering\n"
    latex_str += "\\caption{Statistical comparison of decay models evaluated by Akaike Information Criterion (AIC).}\n"
    latex_str += "\\label{tab:model_comparison}\n"
    latex_str += "\\begin{tabular}{l c c c}\n\\hline\\hline\n"
    latex_str += "\\textbf{Model} & \\textbf{Selection (\\%)} & \\textbf{Mean $R^2$} & \\textbf{Mean AIC} \\\\\n\\hline\n"
    
    for model, r2_col, aic_col in zip(models, r2_cols, aic_cols):
        count = counts.get(model, 0)
        pct = (count / n_total) * 100
        mean_r2 = df[r2_col].mean()
        mean_aic = df[aic_col].mean()
        
        latex_str += f"{model} & {pct:.1f} & {mean_r2:.4f} & {mean_aic:.1f} \\\\\n"
    
    latex_str += "\\hline\\hline\n\\end{tabular}\n\\end{table}\n"
    
    with open(os.path.join(output_dir, f"{base_name}_Table.tex"), "w") as f:
        f.write(latex_str)

def perform_advanced_statistics(fit_data_list, output_dir, base_name):
    if not fit_data_list: return
    df = pd.DataFrame(fit_data_list)
    
    aic_cols = ['AIC_Mono', 'AIC_Hyp', 'AIC_Bi', 'AIC_PowExp']
    model_names = ['Mono-Exponential', 'Hyperbolic', 'Bi-Exponential', 'Power-Exp']
    model_map = dict(zip(aic_cols, model_names))
    
    best_aic_col = df[aic_cols].idxmin(axis=1)
    df['Best_Model_AIC'] = best_aic_col.map(model_map)
    
    # Generate Paper Outputs
    df.to_csv(os.path.join(output_dir, f"{base_name}_Full_Results.csv"), index=False)
    generate_latex_table(df, output_dir, base_name)
    
    print("\n✅ Saved Publication Outputs:")
    print(" 📄 Vector Image: _Multipanel_Fits.pdf")
    print(" 📄 TIFF Image:   _Multipanel_Fits.tiff")
    print(" 📄 Data Table:   _Table.tex (LaTeX Ready)")
    print(" 📄 Raw Data:     _Full_Results.csv")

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

        override_params = MANUAL_OVERRIDES.get(rep_num, {})
        if override_params.get('skip', False): continue
        if fit_end_idx - fit_start_idx < 10: continue

        t_data = counts_df["time"].iloc[fit_start_idx:fit_end_idx].values
        y_data = counts_df["counts"].iloc[fit_start_idx:fit_end_idx].values
        t_fit = t_data - t_data[0]
        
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

        if all(valid.values()): successful_fits.append(fit_res)

    if successful_fits:
        create_multipanel_figure(successful_fits, output_dir, base_name)
        perform_advanced_statistics(successful_fits, output_dir, base_name)

if __name__ == "__main__":
    main()