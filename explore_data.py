
#%%
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d
from sklearn.linear_model import Ridge
base = "sub-001/ses-seq3-009_date-20261109T143558-t10/"
from sandra_functions import analyse_npz_sequences, calc_goal_progress, get_corr_transitions_cohort3

#%%

behaviour = np.load(f"{base}behaviour_data.npz")
traces = behaviour["Ca_traces"]
rewards = behaviour["rewards"]
speed = behaviour["speed"]
position = behaviour["position"]
licks = behaviour["licks"]

# %%
smooth = 10
sspeed = gaussian_filter1d(speed, smooth)
slicks = gaussian_filter1d(licks, smooth)
srews = gaussian_filter1d(rewards, smooth)
sspeed, slicks, srews = [arr/arr.max() for arr in [sspeed, slicks, srews]]

plt.figure()
plt.plot(sspeed[12000:13000])
plt.plot(slicks[12000:13000])
plt.plot(srews[12000:13000])
plt.show()
plt.close()


#%% extract relevant data
session = get_corr_transitions_cohort3(analyse_npz_sequences("001", "ses-seq3-009", "/Users/kris/Documents/behrens/research/sandra_conj", None))


# %%
bins = 20
goal_progress = calc_goal_progress(session, bins = bins)

#%%

activity = gaussian_filter1d(traces[:, :-1], smooth, axis = -1)
activity = (activity - activity.mean(-1)[:, None]) / activity.std(-1)[:, None]

GP_1hot = goal_progress[:, None] == np.arange(1,bins+1)

mean_per_bin = (activity @ GP_1hot) / GP_1hot.sum(0)

reconstructed = mean_per_bin @ GP_1hot.T

residual = activity - reconstructed

#%% plot some example activity

num_panels = 5
fig, axs = plt.subplots(num_panels,1, figsize = (4,8))

for iax, ax in enumerate(axs):
    ax.plot(mean_per_bin[iax::num_panels, :])

plt.show()
plt.close()

