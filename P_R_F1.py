import numpy as np
import matplotlib.pyplot as plt
import os
plt.rcParams["font.family"] = ["Times New Roman", "SimSun"]
def analyze_phase_data(file_path, threshold=0.1):
    
    stats = {
        'P': {'TP': 0, 'FP': 0, 'FN': 0,'errors': []},
        'S': {'TP': 0, 'FP': 0, 'FN': 0,'errors': []}
    }

    with open(file_path, 'r') as f:
        current_event = []
        for line in f:
            line = line.strip()
            if line.startswith('#phase'):
                if current_event:
                    _process_event(current_event, stats, threshold)
                current_event = [line.split(',')]
            else:
                if line:  
                    current_event.append(line.split(','))
        if current_event:
            _process_event(current_event, stats, threshold)

    for phase in ['P', 'S']:
        tp = stats[phase]['TP']
        fp = stats[phase]['FP']
        fn = stats[phase]['FN']
        errors = stats[phase]['errors']
        # Precision
        precision_denominator = tp + fp
        stats[phase]['Precision'] = tp / precision_denominator if precision_denominator > 0 else 0.0
        
        # Recall
        recall_denominator = tp + fn
        stats[phase]['Recall'] = tp / recall_denominator if recall_denominator > 0 else 0.0
        
        # F1
        precision = stats[phase]['Precision']
        recall = stats[phase]['Recall']
        f1_denominator = precision + recall
        stats[phase]['F1'] = 2 * (precision * recall) / f1_denominator if f1_denominator > 0 else 0.0

        stats[phase]['mean_error'] = np.mean(np.abs(errors)) if errors else 0.0
        stats[phase]['std_dev'] = np.std(np.abs(errors), ddof=1) if len(errors) > 1 else 0.0 
    return stats

def _process_event(event, stats, threshold):

    header = event[0]
    true_p = header[1].strip()
    true_s = header[2].strip()

    # P
    _process_phase(event, stats, 'P', true_p, '1', threshold)
    
    # S
    _process_phase(event, stats, 'S', true_s, '2', threshold)

def _process_phase(event, stats, phase_type, true_value, pred_marker, threshold):

    true_exists = true_value != '-1'
    true_time = int(true_value) if true_exists else -1
    
    predictions = [int(pick[1]) for pick in event[1:] if pick[0] == pred_marker]
    
    if true_exists:

        has_tp = False
        for pred in predictions:
            error = (true_time - pred) * 0.01  
            if abs(error) <= threshold:
                stats[phase_type]['errors'].append(error)
                has_tp = True
                break
        
        if has_tp:
            stats[phase_type]['TP'] += 1
        else:
            if predictions:
                stats[phase_type]['FP'] += 1 
            else:
                stats[phase_type]['FN'] += 1 
    else:

        if predictions:
            stats[phase_type]['FP'] += len(predictions) 
        else:
            stats[phase_type]['TP'] += 1  
def plot_error_distribution(stats, save_dir="output"):
    """Save P/S wave error distribution histograms separately"""
    # Create output directory
    os.makedirs(save_dir, exist_ok=True)
    
    # Common plot parameters
    bin_width = 0.1
    bar_color = '#1f77b4'
    figsize = (8, 5)
    
    for phase in ['P', 'S']:
        plt.figure(figsize=figsize)
        errors = stats[phase]['errors']
        
        if not errors:
            print(f"No valid error data for {phase}-wave, skipping plot")
            plt.close()
            continue
        
        # Generate dynamic bins (0.1s intervals)
        min_e = np.floor(min(errors)*10)/10
        max_e = np.ceil(max(errors)*10)/10
        bins = np.arange(min_e, max_e + bin_width, bin_width)
        
        # Plot histogram
        hist, edges = np.histogram(errors, bins=bins)
        centers = (edges[:-1] + edges[1:])/2
        
        bars = plt.bar(centers, hist, 
                      width=bin_width*0.8,  # 80% of bin width
                      color=bar_color,
                      edgecolor='k',
                      alpha=0.7)
        
        # Add value labels
        for bar in bars:
            height = bar.get_height()
            if height > 0:
                plt.text(bar.get_x() + bar.get_width()/2., height,
                        f'{int(height)}',
                        ha='center', va='bottom')
        
        # Axis settings
        plt.xticks(bins, rotation=45)
        plt.xlabel('Time Error (s)\nPositive: late prediction, Negative: early prediction', fontsize=10)
        plt.ylabel('Number of Events', fontsize=10)
        plt.title(f'{phase}-wave Error Distribution ({bin_width}s bins)\n'
                 f"Mean={stats[phase]['mean_error']:.3f}s  "
                 f"Std={stats[phase]['std_dev']:.3f}s",
                 fontsize=12)
        
        # Grid and style
        plt.grid(axis='y', linestyle='--', alpha=0.6)
        plt.gca().set_axisbelow(True)  # Grid behind bars
        
        # Save figure
        save_path = os.path.join(save_dir, f"{phase}_wave_error_distribution.png")
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved {phase}-wave plot to: {save_path}")
        plt.close()
results = analyze_phase_data('odata_Iquique/miniPNW.unet.txt', threshold=0.5)
plot_error_distribution(results)
def print_results(phase):
    print(f"【{phase}_wave】")
    print(f"TP: {results[phase]['TP']}  FP: {results[phase]['FP']}  FN: {results[phase]['FN']}")
    print(f"Mean: {results[phase]['mean_error']:.4f}s")
    print(f"Std:   {results[phase]['std_dev']:.4f}s") 
    print(f"Precision: {results[phase]['Precision']:.4f}")
    print(f"Recall:    {results[phase]['Recall']:.4f}")
    print(f"F1:        {results[phase]['F1']:.4f}\n")

print_results('P')
print_results('S')