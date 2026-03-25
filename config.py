# Model parameters

tau_E = 2
tau_I = 0.4

w_self = 15
w_other = 10

w_EE = w_self
w_EI = w_other
w_IE = w_other
w_II = w_self

a = 1
theta = 8

noise = 0.1055

interruption_mean = 0.56
interruption_std = 0.11

dt = 0.02

tau_gcamp = 0.2

# Plotting parameters

n_bins = 8    # Number of bins for interruption per bout histogram
ecdf_range = (0, 130)  # Range for bout length CDF