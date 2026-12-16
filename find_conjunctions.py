
#%%
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d
from sklearn.linear_model import LinearRegression
from scipy.stats import pearsonr, sem, spearmanr
from sandra_functions import analyse_npz_sequences, get_corr_transitions_cohort3
base = "sub-001/ses-seq3-009_date-20261109T143558-t10/"
# base = "sub-001/ses-seq2-009_date-20261029T153117-t7/"
# base = "sub-001/ses-seq4-012_date-20261129T155224-t13/"
# base = "sub-001/ses-seq5-006_date-20261211T161136/"

# base = "sub-002/ses-seq2-017_date-20261109T152935-t7/"
# base = "sub-002/ses-seq3-016_date-20261202T134933-t9/"

# base = "sub-003/ses-seq2-013_date-20261108T165452-t7/"
# base = "sub-003/ses-seq3-009_date-20261124T160348-t10/"
# base = "sub-003/ses-seq5-004_date-20261202T144720/"

# base = "sub-004/ses-seq2-012_date-20261108T175728-t7/"


subj = base[4:7]
sesh = base.split("/")[1].split("_")[0]

#%% load relevant data
session = get_corr_transitions_cohort3(analyse_npz_sequences(subj, sesh, "./", None))
behaviour = np.load(f"{base}behaviour_data.npz")
traces = behaviour["Ca_traces"]

#%% apply some smoothing
smooth = 10
sspeed = gaussian_filter1d(session["speed"], smooth)
activity = gaussian_filter1d(traces[:, :-1], smooth, axis = -1)
activity = (activity - activity.mean(-1)[:, None]) / activity.std(-1)[:, None]
T = len(sspeed)

#%% extract some additional data features

mask_bins = np.zeros(T, dtype = bool) # only retain periods of correct behaviour
dist_btwn_goal = np.zeros(T) + np.nan # distance between most recent to upcoming goal
time_btwn_goals = np.zeros(T) + np.nan # time between most recent and upcoming goal
goal_progress = np.zeros(T) + np.nan

for correct in session["correct_transitions"]: # list of consecutive correct choices
    mask_bins[correct[2]:correct[3]] = True # keep this interval

for i in range(len(session["rewards"])-1): # now look at every interval between two rewards
    ind0, ind1 = [session["rewards"][ind] for ind in [i, i+1]] # when did it start and end
    inds = np.arange(ind0, ind1) # indices in array

    dist_btwn_goal[inds] = session["position"][ind1] - session["position"][ind0] # distance between the consecutive rewards
    time_btwn_goals[inds] = len(inds) # just measure time in frames
    goal_progress[inds] = np.arange(len(inds)) / len(inds) # next reward starts a new interval at zero

gvel = 1/time_btwn_goals # fractional progress per frame

num_rews, num_corr, frac_time = len(session["rewards"]), len(session["correct_transitions"]), mask_bins.mean()
print("number of rewards:", num_rews, " |   number of correct transitions:", num_corr)
print("fraction of time in 'correct' transition:", frac_time)


#%% compute binned and 1-hot goal progress
num_bins = 10
GP_bins = np.arange(num_bins + 1) / num_bins
GP_binned = np.digitize(goal_progress, bins = GP_bins)-1
GP_1hot = (GP_binned[:, None] == np.arange(num_bins)).astype(float) # turn into a 'place' code
print(np.unique(GP_binned, return_counts = True))
print(GP_1hot.mean(0))


#%% correlate goal progress with (i) speed, and (ii) distance between landmarks. Only consider data from correct trials.

m_gvel, m_speed, m_dist = gvel[mask_bins, None], sspeed[mask_bins, None], dist_btwn_goal[mask_bins, None]
m_GP, m_trace = GP_1hot[mask_bins, :], activity[:, mask_bins].T

for arrs in [(m_gvel, m_speed), (m_gvel, m_dist), (m_speed, m_dist), (1/m_gvel, m_dist)]:
    print(pearsonr(arrs[0], arrs[1]))


# %% fit a multiple regression to goal progress, GP velocity, and their conjunction. Look for unique variance explained.

# Fit a separate intercept and velocity slope in every progress bin.
v = (m_gvel - m_gvel.mean()) / m_gvel.std()
Y = m_trace.astype(float)
Xf = np.column_stack([m_GP, m_GP * v])
full = LinearRegression(fit_intercept=False).fit(Xf, Y)
intercepts, loadings = np.split(full.coef_, 2, axis=1)

# The reduced models retain the first bin as reference and a common velocity term.
P = m_GP[:, 1:]
Xp = np.column_stack([v, P])
Xc = np.column_stack([v, P * v])
Yhats = [full.predict(Xf)] + [LinearRegression().fit(X, Y).predict(X) for X in [Xp, Xc]]

#%% compute unique fractions of total neural variance and plot

vars_exp = [1 - np.var(Y - Yhat, 0) / np.var(Y, 0) for Yhat in Yhats]
uvars = [vars_exp[0] - var for var in vars_exp[1:]] # [conjunctive, progress]


plot_inds = np.argsort(- uvars[0]*(vars_exp[0] > 0.05) )[:6] # some example cells that have meaningful variance and some conjunctive

plt.figure(figsize = (4,4))
plt.scatter(uvars[0], uvars[1])
plt.scatter(uvars[0][plot_inds], uvars[1][plot_inds], c = "r", s = 50)
plt.xlabel("conjunctive")
plt.ylabel("progress")
plt.show()
plt.close()

plt.figure(figsize = (4,4))
plt.scatter(vars_exp[0], uvars[0])
plt.scatter(vars_exp[0][plot_inds], uvars[0][plot_inds], c = "r", s = 50)
plt.xlabel("total")
plt.ylabel("conjunctive")
plt.show()
plt.close()

plt.figure(figsize = (4,3))
plt.hist(uvars[0])
plt.show()
plt.close()

# %% Velocity slopes across all cells and progress bins.
limit = np.abs(loadings).max()
plt.figure(figsize=(5, 3), layout="constrained")
plt.hist(loadings.ravel(), bins=np.linspace(-limit, limit, 41))
plt.axvline(0, color="k", lw=1)
plt.xlabel("Velocity slope (activity SD per velocity SD)")
plt.ylabel("Count")
plt.title(f"{(loadings < 0).sum()} negative, {(loadings > 0).sum()} positive")
plt.show()
plt.close()

# %% Signed velocity modulation where each cell peaks at mean velocity.
preferred_bin = intercepts.argmax(axis=1)
modulation = loadings[np.arange(len(loadings)), preferred_bin]
delta_r2 = uvars[0]
plt.figure(figsize=(5, 4), layout="constrained")
plt.axhline(0, color="grey", lw=1)
plt.scatter(delta_r2, modulation)
plt.scatter(delta_r2[plot_inds], modulation[plot_inds], c="r", label="Example cells")
plt.xlabel("Conjunctive ΔR²")
plt.ylabel("Velocity slope at preferred progress")
plt.title(f"Pearson r = {pearsonr(delta_r2, modulation)[0]:.2f},  Spearman ρ = {spearmanr(delta_r2, modulation)[0]:.2f}")
plt.legend()
plt.show()
plt.close()

# %% plot tuning curves for our example cells at different interval durations

# Compute one tuning curve per interval so each has equal weight.
durations, tuning = [], []
for _, _, a, b in session["correct_transitions"]:
    bins = GP_1hot[a:b]
    durations.append(b - a)
    tuning.append(activity[plot_inds, a:b] @ bins / bins.sum(0))

# Plot mean ± SEM for each duration tertile.
groups = np.digitize(durations, np.quantile(durations, [1/3, 2/3]))
x = (GP_bins[:-1] + GP_bins[1:]) / 2
fig, axs = plt.subplots(2, 3, figsize=(11, 6), layout="constrained")
for ax, cell, curves in zip(axs.flat, plot_inds, np.stack(tuning, axis=1)):
    ax.set(xlim=(0, 1), title=f"Cell {cell}   Conjunctive ΔR² = {uvars[0][cell]:.2%}")
    for i, (name, c) in enumerate([("Short", "tab:red"), ("Medium", "grey"), ("Long", "tab:blue")]):
        y = curves[groups == i]
        mean, err = y.mean(0), sem(y)
        ax.plot(x, mean, color=c, label=f"{name} (n={len(y)})")
        ax.fill_between(x, mean - err, mean + err, color=c, alpha=0.2)

axs.flat[-1].axis("off")
axs.flat[-1].legend(*axs.flat[0].get_legend_handles_labels(), title="Interval duration", loc="center")
fig.supxlabel("Goal progress")
fig.supylabel("Activity (z-score)")
plt.show()
plt.close()

# %%
