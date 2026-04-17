import matplotlib.pyplot as plt
import os

def export_elsevier_formats(fig, output_base):
    """Saves the figure in both Vector PDF and 600 DPI TIFF formats."""
    # Vector graphic for pristine scaling in PDFs
    fig.savefig(f"{output_base}.pdf", format='pdf', dpi=600)
    
    # Raster graphic with lossless compression required by Elsevier production
    fig.savefig(f"{output_base}.tiff", format='tiff', dpi=600, pil_kwargs={"compression": "tiff_lzw"})

def plot_spectrasuite_data(filepath, output_base="spectrum_plot", normalize=False):
    # 1. Set Elsevier publication-quality plotting parameters
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 12,           
        "axes.labelsize": 14,      
        "axes.titlesize": 14,      
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 11,     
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

    wavelengths = []
    intensities = []

    # 2. Parse the text file
    if not os.path.exists(filepath):
        print(f"Error: File '{filepath}' not found.")
        return

    with open(filepath, 'r') as file:
        data_started = False
        for line in file:
            if '>>>>>Begin Processed Spectral Data<<<<<' in line:
                data_started = True
                continue
            
            if data_started:
                parts = line.strip().split()
                if len(parts) >= 2:
                    try:
                        wavelengths.append(float(parts[0]))
                        intensities.append(float(parts[1]))
                    except ValueError:
                        continue

    if not wavelengths:
        print("Error: No data successfully parsed from the file.")
        return

    # 3. Apply Normalization if requested
    if normalize:
        min_val = min(intensities)
        max_val = max(intensities)
        # Min-Max normalization: scales data to sit exactly between 0 and 1
        intensities = [(val - min_val) / (max_val - min_val) for val in intensities]
        y_label = 'Normalized Intensity (a.u.)'
    else:
        y_label = 'Intensity (a.u.)'

    # 4. Create the figure and plot (5.5 inches is a standard 1.5-column width for Elsevier)
    fig, ax = plt.subplots(figsize=(5.5, 4.0))
    
    # Plotting the raw data
    ax.plot(wavelengths, intensities, color='black', linewidth=1.5)

    # 5. Set labels
    ax.set_xlabel('Wavelength (nm)', fontweight='bold')
    ax.set_ylabel(y_label, fontweight='bold')

    # Keep the layout tight
    plt.tight_layout()

    # 6. Export directly to Elsevier-ready formats
    export_elsevier_formats(fig, output_base)
    print(f"✅ Saved Elsevier-ready plots: {output_base}.pdf and {output_base}.tiff")
    
    # Display the plot
    plt.show()

# ==========================================
# Run the code here
# ==========================================
if __name__ == "__main__":
    # Change "LED_4.txt" to your actual file name
    # Do not include the file extension in output_base (it generates both .pdf and .tiff)
    plot_spectrasuite_data(
        filepath="LED_4.txt", 
        output_base="my_research_plot", 
        normalize=True  # <-- Change this to False to keep raw intensity
    )