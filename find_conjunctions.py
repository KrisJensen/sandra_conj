# %% Choose a recording
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr

from analysis_utils import analyse_session, plot_results, plot_tuning_curves, select_examples

base = "sub-001/ses-seq3-009_date-20261109T143558-t10/"
# base = "sub-001/ses-seq2-009_date-20261029T153117-t7/"
# base = "sub-001/ses-seq4-012_date-20261129T155224-t13/"
# base = "sub-001/ses-seq5-006_date-20261211T161136/"

base = "sub-002/ses-seq2-017_date-20261109T152935-t7/"
base = "sub-002/ses-seq3-016_date-20261202T134933-t9/"

base = "sub-003/ses-seq2-013_date-20261108T165452-t7/"
base = "sub-003/ses-seq3-009_date-20261124T160348-t10/"
# base = "sub-003/ses-seq5-004_date-20261202T144720/"

# base = "sub-004/ses-seq2-012_date-20261108T175728-t7/"

smooth = 10
num_bins = 10
n_folds = 10
min_full_r2 = 0.05  # Full-model CV R² cutoff for example cells.
single_gain = True  # True fits one gain per cell, False fits a velocity slope per bin.

# %% Analyse the session and keep the main arrays available for interactive use.
results = analyse_session(base, smooth, num_bins, n_folds, single_gain=single_gain)
session = results["session"]
subj, sesh = session["mouse"], session["session_id"]
sspeed, activity = results["speed"], results["activity"]
goals = results["goals"]
intervals, interval_id = goals["intervals"], goals["interval_id"]
mask_bins = goals["mask_bins"]
dist_btwn_goal, time_btwn_goals = goals["distance"], goals["duration"]
goal_progress, gvel = goals["goal_progress"], goals["gvel"]
GP_bins, GP_binned, GP_1hot = goals["GP_bins"], goals["GP_binned"], goals["GP_1hot"]

# %% Session diagnostics and behavioural correlations on correct transitions.
num_rews, num_corr, frac_time = len(session["rewards"]), len(intervals), mask_bins.mean()
print("number of rewards:", num_rews, " |   number of correct transitions:", num_corr)
print("fraction of time in 'correct' transition:", frac_time)
print(np.unique(GP_binned, return_counts=True))
print(GP_1hot.mean(0))

m_gvel, m_speed, m_dist = gvel[mask_bins, None], sspeed[mask_bins, None], dist_btwn_goal[mask_bins, None]
m_GP, m_trace = GP_1hot[mask_bins], activity[:, mask_bins].T
for x, y in [(m_gvel, m_speed), (m_gvel, m_dist), (m_speed, m_dist), (1/m_gvel, m_dist)]:
    print(pearsonr(x, y))

# %% Cross-validated variance explained and weighted velocity modulation.
vars_exp, uvars = results["vars_exp"], results["uvars"]
intercepts, loadings = results["intercepts"], results["loadings"]
weights, modulation = results["weights"], results["modulation"]
gain = results["gain"]  # Fractional change in tuning amplitude per SD of velocity, or None.
delta_r2 = uvars[0]
plot_inds = select_examples(vars_exp, uvars, min_full_r2)
figures = plot_results(vars_exp, uvars, modulation, plot_inds)
plt.show()

# %% Example tuning curves by interval duration.
groups = results["groups"]
tuning = results["tuning"][:, plot_inds]
fig = plot_tuning_curves([(results, cell) for cell in plot_inds])
plt.show()

# %%
