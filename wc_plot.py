import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import seaborn as sns
from statsmodels.distributions.empirical_distribution import ECDF

from config import n_bins, ecdf_range

def plot_interruption_n_histogram(interruption_n, ax=None, error='std', plot_type='distrib', **kwargs):
    '''Plot the histogram of interruption numbers. Accepts one data, can be real or simulated.'''

    if ax is None:
        plt.figure()
        ax = plt.gca()
    
    if isinstance(interruption_n, np.ndarray) and interruption_n.ndim == 1:     # plot data histogram without error bars
        ax.hist(interruption_n, range=(0, n_bins), bins=n_bins, density=True, **kwargs)

    elif (isinstance(interruption_n, list) and all(isinstance(item, np.ndarray) for item in interruption_n)) or (isinstance(interruption_n, np.ndarray) and interruption_n.ndim == 2):   # plot simulation histogram with error bars
        bins = np.arange(0, n_bins+1)  # 8 bins from 0 to 8
        bin_centers = (bins[:-1] + bins[1:]) / 2

        hist_vals = []
        for trial in interruption_n:
            hist, _ = np.histogram(trial, bins=bins, range=(0, 8), density=True)
            hist_vals.append(hist)
        hist_vals = np.array(hist_vals)  # shape (n_trials, 8)

        hist_mean = np.mean(hist_vals, axis=0)
        ax.bar(bin_centers, hist_mean, width=1, **kwargs)

        if plot_type != 'mean':
            if error == 'std':
                hist_error = np.std(hist_vals, axis=0)
            elif error == 'sem':
                hist_error = np.std(hist_vals, axis=0) / np.sqrt(len(interruption_n))
            ax.errorbar(bin_centers, hist_mean, yerr=hist_error, fmt='none', ecolor='black', capsize=3, linewidth=1.2)

    elif isinstance(interruption_n, list) and all(isinstance(item, list) for item in interruption_n):   # plot simulation histogram with error bars for multiple trials
        bins = np.arange(0, n_bins+1)  # 8 bins from 0 to 8
        bin_centers = (bins[:-1] + bins[1:]) / 2

        hist_vals = []
        for trial in interruption_n:
            hist_vals_trial = []
            for mouse in trial:
                hist, _ = np.histogram(mouse, bins=bins, range=(0, 8), density=True)
                hist_vals_trial.append(hist)
            hist_vals_trial = np.array(hist_vals_trial)  # shape (n_mice, 8)
            hist_mean_trial = np.mean(hist_vals_trial, axis=0)
            hist_vals.append(hist_mean_trial)
        
        hist_vals = np.array(hist_vals)  # shape (n_trials, 8)
        hist_mean = np.mean(hist_vals, axis=0)
        ax.bar(bin_centers, hist_mean, width=1, **kwargs)

        if plot_type != 'mean':
            if error == 'std':
                hist_error = np.std(hist_vals, axis=0)
            elif error == 'sem':
                hist_error = np.std(hist_vals, axis=0) / np.sqrt(len(interruption_n))
            ax.errorbar(bin_centers, hist_mean, yerr=hist_error, fmt='none', ecolor='black', capsize=3, linewidth=1.2)

    else:
        raise ValueError("bout_length must be a list or array-like with 1-3 dimensions.")
    
    ax.set_ylim(0, 1)
    ax.set_xlabel('Interruption Number')
    ax.set_ylabel('Probability')
    

def plot_bout_length_cdf(bout_length, ax=None, error='std', plot_type='distrib', **kwargs):
    '''Plot the cumulative distribution function (CDF) of bout lengths. Accepts both simulated and real data together.'''

    if ax is None:
        plt.figure()
        ax = plt.gca()

    if isinstance(bout_length, np.ndarray) and bout_length.ndim == 1:
        # Plot a single line of ECDF
        ecdf_real = ECDF(bout_length)
        ax.plot(ecdf_real.x, ecdf_real.y, linewidth=2, **kwargs)

    elif (isinstance(bout_length, list) and all(isinstance(item, np.ndarray) for item in bout_length)) or (isinstance(bout_length, np.ndarray) and bout_length.ndim == 2):
    
        # Interpolate each trial's ECDF to the same x_vals, and calculate mean and std
        x_vals = np.linspace(*ecdf_range, 50)
        ecdf_vals = []
        for mouse in bout_length:
            ecdf = ECDF(mouse)
            ecdf_interp = np.interp(x_vals, ecdf.x, ecdf.y)
            ecdf_interp[0] = 0
            ecdf_vals.append(ecdf_interp)

        ecdf_vals = np.array(ecdf_vals)  # shape (n_trials, len(x_vals))
        ecdf_mean = np.mean(ecdf_vals, axis=0)

        if plot_type != 'mean':
            if error == 'std':
                ecdf_error = np.std(ecdf_vals, axis=0) # standard deviation
            elif error == 'sem':
                ecdf_error = np.std(ecdf_vals, axis=0) / np.sqrt(len(bout_length)) # standard error of the mean
            
            # Plot mean with shaded error
            ax.plot(x_vals, ecdf_mean, linewidth=2, **kwargs)
            ax.fill_between(x_vals, ecdf_mean - ecdf_error, ecdf_mean + ecdf_error, alpha=0.5, linewidth=0.0, **kwargs)
        
        else:
            ax.plot(x_vals, ecdf_mean, linewidth=2, **kwargs)

    elif isinstance(bout_length, list) and all(isinstance(item, list) for item in bout_length):
        x_vals = np.linspace(*ecdf_range, 50)
        ecdf_vals = []

        for trial in bout_length:
            ecdf_vals_trial = []
            for mouse in trial:
                ecdf = ECDF(mouse)
                ecdf_interp = np.interp(x_vals, ecdf.x, ecdf.y)
                ecdf_interp[0] = 0
                ecdf_vals_trial.append(ecdf_interp)
            ecdf_vals_trial = np.array(ecdf_vals_trial)  # shape (n_trials, len(x_vals))
            ecdf_mean_trial = np.mean(ecdf_vals_trial, axis=0)
            ecdf_vals.append(ecdf_mean_trial)
        
        ecdf_vals = np.array(ecdf_vals)  # shape (n_trials, len(x_vals))
        ecdf_mean = np.mean(ecdf_vals, axis=0)

        ax.plot(x_vals, ecdf_mean, linewidth=2, **kwargs)

        if plot_type != 'mean':
            if error == 'std':
                ecdf_error = np.std(ecdf_vals, axis=0) # standard deviation
            elif error == 'sem':
                ecdf_error = np.std(ecdf_vals, axis=0) / np.sqrt(len(bout_length)) # standard error of the mean
            
            # Plot mean with shaded error
            ax.plot(x_vals, ecdf_mean, linewidth=2, **kwargs)
            ax.fill_between(x_vals, ecdf_mean - ecdf_error, ecdf_mean + ecdf_error, alpha=0.5, linewidth=0.0, **kwargs)
        
        else:
            ax.plot(x_vals, ecdf_mean, linewidth=2, **kwargs)

    else:
        raise ValueError("bout_length must be a list or array-like with 1-3 dimensions.")

    # Formatting
    ax.set_ylabel("Proportion")
    # ax.legend(loc='lower right')
    ax.set_xlim(*ecdf_range)
    ax.set_ylim(0, 1)
    ax.spines['right'].set_visible(False)
    ax.spines['top'].set_visible(False)


def plot_energy_comparison(wc_1, wc_2, ax=None, E_range=(-2, 2), colors=('black', 'red'), names=('Model 1', 'Model 2')):
    '''Plot the energy landscape of two models for comparison.'''
    
    if ax is None:
        plt.figure()
        ax = plt.gca()

    E_range_array = np.arange(*E_range, 0.005)
    
    # Model 1
    dV_1 = np.array([(-E + wc_1.gain(wc_1.w_EE * E - wc_1.w_IE * wc_1.I_hat(E) + wc_1.current))/wc_1.tau_E for E in E_range_array])
    V_1 = -np.cumsum(dV_1) * 0.005
    V_1 -= V_1[int((wc_1.E_threshold - E_range[0]) * 200)]  # Normalize to zero at the threshold

    # Model 2
    dV_2 = np.array([(-E + wc_2.gain(wc_2.w_EE * E - wc_2.w_IE * wc_2.I_hat(E) + wc_2.current))/wc_2.tau_E for E in E_range_array])
    V_2 = -np.cumsum(dV_2) * 0.005
    V_2 -= V_2[int((wc_2.E_threshold - E_range[0]) * 200)]  # Normalize to zero at the threshold

    ax.fill_between(E_range_array, 0, 1, where=E_range_array < 0,
                color='yellow', alpha=0.5, transform=ax.get_xaxis_transform())

    ax.plot(E_range_array - wc_1.E_threshold, V_1, label=names[0], color=colors[0])
    ax.plot(E_range_array - wc_2.E_threshold, V_2, label=names[1], color=colors[1])

    ax.set_xlabel('E - E_threshold')
    ax.set_ylabel('Energy V')
    # ax.legend()
    