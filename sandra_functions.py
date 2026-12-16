
#%%

from pathlib import Path
import pandas as pd
import numpy as np
from scipy.ndimage import gaussian_filter1d
import re
import yaml
import pickle


def match_session_folder(mouse_path, key):
    """The session folder in mouse_path whose name contains `key` (a date, session tag or id), or None.

    A plain substring match is ambiguous for short tags: 't1' is also in '...-t10' and '...-t11'.
    Folders where `key` stands as a whole token (not preceded or followed by a letter or digit, e.g.
    '-t1' at the end of the name or 'full030_') therefore win. Only when there is none does it fall
    back to the substring match (so a date such as '20261007' still finds '..._date-20261007T145727').
    If several folders still match (cohort3's funcimg tree has one folder per suite2p rerun of the same
    recording), it keeps the old behaviour of returning the last one listed, but prints a warning."""
    folders = [f for f in Path(mouse_path).iterdir() if f.is_dir() and key in f.name]
    token = re.compile(rf'(?<![0-9A-Za-z]){re.escape(key)}(?![0-9A-Za-z])')
    exact = [f for f in folders if token.search(f.name)]
    matches = exact or folders
    if len(matches) > 1:
        print(f"WARNING: '{key}' matches several session folders in {mouse_path}: "
              + ', '.join(sorted(f.name for f in matches)) + f"; using {matches[-1].name}")
    return matches[-1] if matches else None



def find_base_path(mouse,session,root):
    # whole-token match first, so 't1' does not pick up '-t10' / '-t11' (see match_session_folder)
    base_path = match_session_folder(Path(root) / f"sub-{mouse}", session)
    if base_path is not None:
        print(f"Found folder: {base_path}")
    return base_path

def find_roicat_path(mouse,root):
    return Path(root) / f"sub-{mouse}" / 'funcimg_tracked'

def load_settings(base_path):
    settings_path = Path(base_path) / "behav"
    print(list(settings_path.glob("*.yaml")))
    settings_file = list(settings_path.glob("*.yaml"))[0]
    with open(settings_file, "r") as f:
        ses_settings = yaml.safe_load(f)

    return ses_settings, None


def load_session_npz(base_path):
    '''Load behaviour data for valid funcimg frames'''
    data = np.load(base_path + '/behaviour_data.npz')
    return data


def parse_stable_goal_ids(ses_settings):
    '''Identify the number of landmarks and goals for stable world sequences'''

    trial = get_trial_settings(ses_settings)

    num_lms = len(trial['landmarks'])
    num_goals = ses_settings['availableRewardPositions']
    lm_ids = np.arange(num_lms)
    goal_counter = 0
    goals = []
    while goal_counter < num_goals:
        for i in range(num_lms):
            for j in trial['landmarks'][i]:
                if j['rewardSequencePosition'] == goal_counter:
                    goals.append(i)
                    goal_counter += 1
                    if goal_counter >= num_goals:
                        break
                    
    return goals, lm_ids


def parse_random_goal_ids(ses_settings):
    '''Identify the number of landmarks and goals for random world sequences'''
    rew_odour, _, non_rew_odour, _ = parse_rew_lms(ses_settings)

    trial = get_trial_settings(ses_settings)
    num_lms = len(rew_odour) + len(non_rew_odour)
    num_goals = ses_settings['availableRewardPositions']
    lm_ids = np.arange(num_lms)

    goal_counter = 0
    goals = []
    while goal_counter < num_goals:
        for i in range(num_lms):
            for j in trial['landmarks'][i]:
                if j['rewardSequencePosition'] == goal_counter:
                    goals.append(i)
                    goal_counter += 1
                    if goal_counter >= num_goals:
                        break

    return goals, lm_ids


def calculate_corr_length(ses_settings):
    trial = get_trial_settings(ses_settings)
    landmarks = trial['landmarks']
    if len(trial['offsets']) == 1:
        offset = trial['offsets'][0]
    else:
        print("Cannot compute corridor lengths when offsets are randomised")

    sum_length = 0
    for lm in landmarks:
        sum_length += lm[0]['size']
        sum_length += offset
    return sum_length


def create_session_struct_npz(data, ses_settings, world):

    position = np.nan_to_num(data['position'], nan=0.0)
    rewards = np.where(data['rewards'])[0]
    speed = np.nan_to_num(data['speed'], nan=0.0)
    licks = data['licks'] # TODO licks has a different definition for cohort 2
    
    if world == 'stable':
        goal_ids, lm_ids = parse_stable_goal_ids(ses_settings)
    elif world == 'random':
        goal_ids, lm_ids = parse_random_goal_ids(ses_settings)
    num_landmarks = len(lm_ids) # unique number of lm ids

    tunnel_length = calculate_corr_length(ses_settings)
    lick_threshold = ses_settings['velocityThreshold']

    session = {'position': position,
               'licks': licks, 
               'rewards': rewards, 
               'goal_ids': goal_ids, 
               'lm_ids': lm_ids,
               'num_landmarks': num_landmarks,
               'tunnel_length': tunnel_length,
               'lick_threshold': lick_threshold,
               'speed': speed}
    
    return session


def extract_int(s: str) -> int:
    m = re.search(r'\d+', s)
    if m:
        return int(m.group())
    else:
        raise ValueError(f"No digits found in string: {s!r}")


def estimate_lm_events(sess_dataframe,ses_settings):

    lm_position = sess_dataframe['LM_Position'].values[sess_dataframe['LM_Count'].values >= 0]
    lm_position_idx = np.array([np.where(sess_dataframe['LM_Position'].values == lm)[0][0] for lm in lm_position])
    true_pos = sess_dataframe['Position'].values[lm_position_idx]

    lm_time = sess_dataframe.index[sess_dataframe['LM_Count'].values >= 0]

    lm_odour = sess_dataframe['LM_Odour'].values[sess_dataframe['LM_Count'].values >= 0]
    lm_odour = [extract_int(odour) for odour in lm_odour]

    lm_index = sess_dataframe['Buffer'].values[sess_dataframe['LM_Count'].values >= 0]

    lm_df = pd.DataFrame({
        'time': lm_time,
        'Position': true_pos,
        'Index': lm_index,
        'Odour': lm_odour
    }).set_index('time')

    # See parse_session_functions_cohort3.estimate_lm_events's equivalent comment -- lm_position
    # (nominal, exactly 0/10/20/...) not lm_df['Position'] (true_pos, the noisy continuously-
    # measured sensor position, essentially never exactly 0 even for a genuine landmark-0 visit).
    if lm_position[0] != 0 and not 'initialCorridorOffset' in ses_settings:
        # Add initial landmark at position 0 if not present
        initial_lm = pd.DataFrame({
            'time': [pd.NaT],
            'Position': [0],
            'Index': [-1],
            'Odour': [0]  # Assume first odour is the initial one
        }).set_index('time')
        lm_df = pd.concat([initial_lm, lm_df]).reset_index().set_index('time')

    return lm_df

def get_lap_idx(session):
    # Divide the session dataframe into laps based on the position and corridor length
    if session['world'] == 'stable':
        if 'initialCorridorOffset' in session: #if the session starts with an offset, we need to account for that in the lap calculation by subtracting the start of the first LM
            session['num_laps'] = int(np.ceil((session['position'].max() - session['landmarks'][0][0]) / session['tunnel_length']))
        else:
            session['num_laps'] = int(np.ceil(session['position'].max() / session['tunnel_length']))
    elif session['world'] == 'random':
        session['num_laps'] = 1
    # For each position, determine which lap it belongs to
    if 'initialCorridorOffset' in session:
        session['lap_idx'] = ((session['position'] - session['landmarks'][0][0]) // session['tunnel_length']).astype(int)
    else:
        session['lap_idx'] = (session['position'] // session['tunnel_length']).astype(int)

    return session


def find_closest_events(
    df: pd.DataFrame,
    idx: int,
    pos_window: float = 3.0,
    event_priority=["release", "prepare", "flush"],
    choose = 'earliest',
    verbose = False,
):
    """
    For each idx, find the nearest event based on Position.

    For each event type in priority:
        - Search in a zigzag pattern around the idx:
          row, row-1, row+1, row-2, row+2, ...
        - At each candidate row j:
            * Require |Position(j) - pos0| <= pos_window
            * Skip odour 0
        - Stop searching in a direction once Position falls outside pos_window
        - Each candidate row is saved into a list candidate_idx
    
    Final steps choose representative idx from candidate_idx based on: choose
    """
    events_col = df["Events"].astype("string")
    n_rows = len(df)
    pos0 = df.at[idx, "Position"]

    candidate_idx = []
    chosen_idx = None
    chosen_event = None
    odour = None
    chosen_pos = None

    for ev_type in event_priority:
        # ---------- Zigzag search around idx ----------
        offset = 0
        up_active = True
        down_active = True

        while up_active or down_active:
            # Check current / upward direction: idx - offset
            if up_active:
                j_up = idx - offset
                if j_up < 0:
                    up_active = False
                else:
                    if abs(df.at[j_up, "Position"] - pos0) > pos_window:
                        # we assume Position is monotonic, so further up is outside window
                        up_active = False
                    else:
                        ev = events_col.iat[j_up]
                        if ev is not None and not pd.isna(ev) and "odour0" not in ev:
                            if ev_type in ev:
                                candidate_idx.append(j_up)

            # Check downward direction only for offset > 0 to avoid double-checking idx
            if offset > 0 and down_active:
                j_down = idx + offset
                if j_down >= n_rows:
                    down_active = False
                else:
                    if abs(df.at[j_down, "Position"] - pos0) > pos_window:
                        # we assume Position is monotonic, so further down is outside window
                        down_active = False
                    else:
                        ev = events_col.iat[j_down]
                        if ev is not None and not pd.isna(ev) and "odour0" not in ev:
                            if ev_type in ev:
                                candidate_idx.append(j_down)

            offset += 1  # expand zigzag radius

    if len(candidate_idx) > 0:
        if choose == 'earliest':
            chosen_idx = min(candidate_idx)
            chosen_event = events_col.iat[chosen_idx]
            chosen_pos = df.at[chosen_idx, "Position"]
            odour = extract_int(chosen_event)
        elif choose == 'average':
            center_idx = candidate_idx[0]
            chosen_idx = int(np.average(candidate_idx))

            chosen_pos = df.at[chosen_idx, "Position"]
            odour = extract_int(events_col.iat[center_idx])
            chosen_event = 'Estimated release: odour' + str(odour)
        else:
            raise NotImplementedError

        if verbose:
            if chosen_event is None:
                raise ValueError(
                    f"No event of types {event_priority} found within ±{pos_window} "
                    f"for expected release event around idx: {idx}."
                )

    return chosen_idx, chosen_event, odour, chosen_pos


def estimate_release_events(sess_dataframe, ses_settings):
    trial = get_trial_settings(ses_settings)
    lm_size = trial['landmarks'][0][0]['size']
    lm_gap = lm_size + trial['offsets'][0]

    tmp = sess_dataframe.reset_index(drop=False, inplace=False)
    release_subset = tmp[tmp['Events'].str.contains('release', na=False) & ~tmp['Events'].str.contains('odour0', na=False)][['Events', 'Position']]
    release_subset = release_subset.dropna(subset='Events', how='all')

    release_subset_pos = release_subset['Position'].to_numpy()

    # Step 1: Make empty df to store results
    df = pd.DataFrame(np.nan, index=range(1000), columns=["pos", "idx", "released_odour"])
    last_val = release_subset_pos[-1]
    # Fill positions from the bottom upwards
    # This because there are less drifts as sessions progress
    for i in range(len(df)):
        df.loc[len(df)-1 - i, "pos"] = last_val - lm_gap * i

    # Step 2: Find release from idx match (strongest crteria, but it works!)
    for i in reversed(df.index):
        pos_val = df.at[i, "pos"]
        if np.isnan(pos_val):
            continue  # skip rows where pos is NaN

        # find index of closest-position row in events_df
        idx_closest = (tmp["Position"] - pos_val).abs().idxmin()
        event_closest = tmp.loc[idx_closest, "Events"]
        pos_closest = tmp.loc[idx_closest, "Position"]

        # ONLY fill df if this event is a release event
        if isinstance(event_closest, str) and event_closest.startswith("release"):
            df.at[i, "idx"] = idx_closest
            df.at[i, "released_odour"] = extract_int(event_closest)
            df.at[i, "pos"] = pos_closest
        else:
            df.at[i, "idx"] = idx_closest # Only store possible candidates

    # Step 3: Clean df by removing neagtive pos rows
    last_negative_idx = df[df["pos"] < 0].index.max() -1 # keep the last one, just in case
    df = df.loc[last_negative_idx+1:].reset_index(drop=True)

    # Step 4: Find closest release events. If there are multiple release, use earliest
    for i in reversed(df.index):
        if ~np.isnan(df.at[i, "released_odour"]):
            continue # we have already identified odour
        else:
            closed_idx = int(df.at[i, "idx"])
            chosen_idx, _, odour, chosen_pos = find_closest_events(tmp, closed_idx, pos_window = lm_size / 2, event_priority=["release"], choose = "earliest")
            if odour is not None:
                df.at[i, "idx"] = chosen_idx
                df.at[i, "released_odour"] = odour
                df.at[i, "pos"] = chosen_pos

    # Step 5: Find closest prepare and flush events.
    for i in reversed(df.index):
        if ~np.isnan(df.at[i, "released_odour"]):
            continue # we have already identified odour
        else:
            closed_idx = int(df.at[i, "idx"])
            chosen_idx, _, odour, chosen_pos = find_closest_events(tmp, closed_idx, pos_window = lm_size /2, event_priority=["prepare", "flush"], choose = "average")
            if odour is not None:
                df.at[i, "idx"] = chosen_idx
                df.at[i, "released_odour"] = odour
                df.at[i, "pos"] = chosen_pos

    # Step 6: Clean the output format
    result = []
    for i, row in df.iterrows():
        if pd.isna(row["released_odour"]) or int(row["released_odour"]) == 0:
            continue  # no odour released → skip
        idx = int(row["idx"])
        if i == 0 and np.isnan(row["released_odour"]):
            continue # this means nothing was released. We check this at Step 7
        # get timestamp from summary dataframe
        ts = tmp.loc[int(idx), "time"]

        entry = [ts, float(row["pos"]), int(idx), int(row["released_odour"])]
        result.append(entry)

    # Step 7: Add the first odour stimulus that VR ABCD forgot
    # sometimes the VR drops the first release event, check for that and add first element if needed
    first_release = extract_int(ses_settings['trial']['landmarks'][0][0]['odour'])
    # if first_release != result[0][3]:
    if first_release != 0 and (len(result) == 0 or first_release != result[0][3]):
        result = [[pd.NaT, 0, -1, first_release]] + result

    result_df = pd.DataFrame(result,
                              columns=["time", "Position", "Index", "Odour"]
                              ).set_index("time")

    return result_df


def get_landmark_positions(session, sess_dataframe, ses_settings):
    '''Get the start and end of each landmark -- a fixed lm_size-wide window anchored at each
    release position, matching calc_hit_fa's window exactly (including its LM_offset=3
    correction for the constant offset between logged Position and LM_Position when
    'LM_Count' is present). Before this fix, this window wasn't offset the same way
    calc_hit_fa's is, so it was shifted 3 position-units later than the raw pipeline's
    equivalent window -- letting some licks in the gap between landmarks count as "licked"
    here when the raw pipeline (correctly) wouldn't have counted them, and vice versa
    at the corridor edges.'''
    if 'LM_Count' in sess_dataframe.columns:
        result_df = estimate_lm_events(sess_dataframe,ses_settings)
        LM_offset = 3
    else:
        result_df = estimate_release_events(sess_dataframe, ses_settings)
        LM_offset = 0
    trial = get_trial_settings(ses_settings)
    lm_size = trial['landmarks'][0][0]['size']

    release_positions = result_df['Position'].values
    landmarks = np.zeros((len(release_positions), 2))
    for lm, pos in enumerate(release_positions):
        landmarks[lm,0] = pos - LM_offset
        landmarks[lm,1] = pos - LM_offset + lm_size

    session['landmarks'] = landmarks
    # logged position at each landmark's release event -- get_licks_rewards_npz uses it to mirror
    # calc_hit_fa's "only licks at/after the release" rule
    session['lm_release_pos'] = release_positions

    return session

def get_event_parsed(sess_dataframe, ses_settings):

    lick_position = sess_dataframe['Position'].values[sess_dataframe['Licks'].values > 0]
    lick_times = sess_dataframe.index[sess_dataframe['Licks'].values > 0]
    reward_times = sess_dataframe.index[sess_dataframe['Rewards'].notna()]
    reward_positions = sess_dataframe['Position'].values[sess_dataframe['Rewards'].notna()]

    if 'LM_Count' in sess_dataframe.columns:
        release_df = estimate_lm_events(sess_dataframe,ses_settings)
    else:
        release_df = estimate_release_events(sess_dataframe, ses_settings)

    return lick_position, lick_times, reward_times, reward_positions, release_df


def parse_rew_lms(ses_settings):
    rew_odour = []
    rew_texture = []
    non_rew_odour = []
    non_rew_texture = []
    index = []
    trial = get_trial_settings(ses_settings)

    for i in trial['landmarks']:
        for j in i:
            if j['rewardSequencePosition'] > -1:
                if not np.isin(j['rewardSequencePosition'], index): # avoid double counting of odours
                    rew_odour.append(j['odour'])
                    rew_texture.append(j['texture'])
                    index.append(j['rewardSequencePosition'])
            else:
                non_rew_odour.append(j['odour'])
                non_rew_texture.append(j['texture'])

    rew_odour = np.array(rew_odour)[np.argsort(index)]
    rew_texture = np.array(rew_texture)[np.argsort(index)]
    non_rew_odour = np.unique(non_rew_odour)
    non_rew_texture = np.unique(non_rew_texture)
    non_rew_odour = non_rew_odour[non_rew_odour != 'odour0']
    non_rew_texture = non_rew_texture[non_rew_texture != 'grey']
    return rew_odour, rew_texture, non_rew_odour, non_rew_texture


def find_targets_distractors(sess_dataframe,ses_settings):
    
    lick_position, lick_times, reward_times, reward_positions, release_df = get_event_parsed(sess_dataframe, ses_settings)
    rew_odour, rew_texture, non_rew_odour, non_rew_texture = parse_rew_lms(ses_settings)

    target_id = []
    target_positions = []
    for i in range(len(rew_odour)):
        test_int = extract_int(rew_odour[i])
        matches = release_df[release_df["Odour"] == test_int] # does released odour match with test_int
        pos = matches["Position"].tolist()

        target_id.extend([i] * len(pos))
        target_positions.extend(pos)

    distractor_id = []
    distractor_positions = []
    for i in range(len(non_rew_odour)):
        test_int = extract_int(non_rew_odour[i])
        matches = release_df[release_df["Odour"] == test_int] # does released odour match with test_int
        pos = matches["Position"].tolist()

        distractor_id.extend([i + len(rew_odour)] * len(pos)) # offset distractor IDs
        distractor_positions.extend(pos)
    
    all_release_positions = release_df["Position"].tolist()
    was_target = np.zeros(len(all_release_positions))
    lm_id = np.zeros(len(all_release_positions))
    for idx, pos in enumerate(all_release_positions):
        if pos in target_positions:
            was_target[idx] = 1
            lm_id[idx] = target_id[np.where(np.isclose(target_positions, pos))[0][0]]
        elif pos in distractor_positions:
            was_target[idx] = 0
            lm_id[idx] = distractor_id[np.where(np.isclose(distractor_positions, pos))[0][0]] 
    
    return target_positions, distractor_positions, target_id, distractor_id, was_target, lm_id


def get_trial_settings(ses_settings):
    """Handle both old (dict) and new (list of dicts) trial settings format."""
    trial = ses_settings['trial']
    if isinstance(trial, list):
        return trial[0]['trial']
    return trial

def get_goal_positions(session, sess_dataframe, ses_settings):
    '''Get the start and end of each goal landmark'''
    target_positions, _, _, _, _, _ = find_targets_distractors(sess_dataframe, ses_settings)
    trial = get_trial_settings(ses_settings)
    lm_size = trial['landmarks'][0][0]['size']

    goals = np.zeros((len(target_positions), 2))
    for i, pos in enumerate(np.sort(target_positions)):
        goals[i,0] = pos
        goals[i,1] = pos + lm_size
    
    session['goals'] = goals

    return session


def get_lm_idx(session):
    # Get landmark idx for each datapoint
    lm_idx = np.zeros(len(session['position']))
    for i in range(len(session['landmarks'])):
        lm = session['landmarks'][i]
        lm_entry = np.where((session['position'] > lm[0]) & (session['position'] < lm[1]))[0]
        lm_idx[lm_entry] = i+1

    session['lm_idx'] = lm_idx

    return session


def threshold_licks(session):
    # Threshold licks based on speed 
    speed_ok = session['speed'] < session['lick_threshold']
    licked = session['licks'] > 0
    threshold_mask = speed_ok & licked

    licks_idx = np.where(threshold_mask)[0]
    thresholded_licks = np.zeros(len(session['licks']))
    thresholded_licks[licks_idx] = session['licks'][licks_idx]
    # thresholded_licks = session['licks'][licks_idx]

    session['thresholded_licks'] = thresholded_licks
    session['licks_idx'] = licks_idx

    return session


def get_licks_idx(session, lick_threshold=True):
    '''Get the idx of licks in the session'''

    if lick_threshold:
        session = threshold_licks(session)
    else:
        licks_idx = np.where(session['licks'])[0]
        session['licks_idx'] = licks_idx

    return session 

def get_licks_per_lap(session):
    # Get position and frame index for each lick 
    lick_frames = {}
    lick_positions = {}
    for i in range(session['num_laps']):
        if session['num_laps'] == 1:
            lap_ix = np.where(session['lap_idx'] == i+1)[0]
        else:
            lap_ix = np.where(session['lap_idx'] == i)[0]
        # licks_per_lap_ix = np.intersect1d(lap_ix, session['thresholded_licks'])
        licks_per_lap_ix = np.intersect1d(lap_ix, session['licks_idx'])
        lick_frames[i] = licks_per_lap_ix
        lick_positions[i] = session['position'][licks_per_lap_ix]

    session['licks_per_lap'] = lick_positions
    session['licks_per_lap_frames'] = lick_frames

    return session


def create_odour_lm_mapping(ses_settings):
    '''Create a list of rewarded and non-rewarded odours based on the order in which they are created in the session settings file'''
    
    odour_lm_id_mapping = []
    for lm_list in ses_settings['trial']['landmarks']:
        for lm in lm_list:
            odour_id = extract_int(lm['odour'])
            if np.isin(odour_id, odour_lm_id_mapping) or odour_id == 0:
                break
            else:
                odour_lm_id_mapping.append(odour_id)

    return odour_lm_id_mapping


def get_random_lm_sequence(sess_dataframe, ses_settings):
    '''Create a list with lm ids for each lm in the random world'''
    odour_lm_id_mapping = create_odour_lm_mapping(ses_settings)

    _, _, _, _, release_df = get_event_parsed(sess_dataframe, ses_settings)

    release_ids = release_df['Odour'].to_numpy()
    lm_ids_list = np.empty(len(release_ids), dtype=int)
    for i, odour in enumerate(release_ids):
        matches = np.where(odour_lm_id_mapping == odour)[0]
        if len(matches) == 0:
            lm_ids_list[i] = np.nan
        else:
            lm_ids_list[i] = matches[0]

    return lm_ids_list


def get_lms_visited(session, sess_dataframe, ses_settings):
    # Calculate number of landmarks visited
    # Only landmarks the frame-aligned data actually exits count as visited. session['landmarks']
    # comes from the full raw Bonsai session, but when imaging stops before behaviour (e.g.
    # holography sub-001 t1) the npz ends several landmarks earlier -- the old check only dropped
    # the single landmark the session ended inside, so get_lm_entry_exit later found no entry
    # frame for the rest and crashed.
    num_lms = int(np.sum(session['landmarks'][:,1] < session['position'][-1]))

    if session['world'] == 'stable':
        all_lms = np.array([])  # landmark ids
        for i in range(session['num_laps']):
            all_lms = np.append(all_lms, session['lm_ids'])
        all_lms = all_lms.astype(int)[:num_lms]
    elif session['world'] == 'random':
        all_lms = get_random_lm_sequence(sess_dataframe, ses_settings)
        all_lms = all_lms[:num_lms]
        
    all_landmarks = session['landmarks']  
    for i in range(1, session['num_laps']):  
        all_landmarks = np.concatenate((all_landmarks, session['landmarks']), axis=0)
    all_landmarks = all_landmarks[:num_lms]  # landmark positions

    session['all_landmarks'] = all_landmarks
    session['all_lms'] = all_lms

    return session


def get_data_lm_idx(session):
    """Get the landmark id of every data entry"""
    
    # Find landmark entry and exit idx
    lm_entry, lm_exit = get_lm_entry_exit(session)

    # Find datapoints within a landmark
    lm_idx = np.zeros(len(session['position']))
    for i in range(len(session['all_lms'])):
        lm_idx[lm_entry[i]:lm_exit[i]+1] = i+1

    session['data_lm_idx'] = lm_idx

    return session 


def get_licks_rewards_npz(session):
    """Uses session['data_lm_idx'] (get_data_lm_idx/get_lm_entry_exit: a contiguous
    [entry_frame, exit_frame] range per landmark visit) rather than session['lm_idx']
    (get_lm_idx: re-checks each frame's own position value against the landmark's position
    window). The two aren't quite the same: raw's calc_hit_fa only counts a lick if it comes
    at or after that landmark's own release event, i.e. by event/frame order -- but
    session['position'] is itself a per-frame *mean* (see build_behaviour_data.py's
    binned_statistic), so right at a landmark transition a frame's smoothed position value
    can already read as "inside the next landmark's window" a frame or two before that
    landmark's entry, letting position-value matching (lm_idx) mis-attribute a lick to the
    wrong (usually next) visit. Frame-range matching (data_lm_idx) doesn't have this failure
    mode, since each frame belongs to exactly one contiguous visit by construction -- matching
    raw's by-release-event ordering much more closely.

    data_lm_idx alone isn't quite enough on its own, though: since it assigns the *whole*
    contiguous entry-to-exit frame range to a visit regardless of each frame's own position,
    a brief backward wiggle in the frame-binned position signal right after entry (binning
    noise, not real backward movement) can pull in frames whose position value has dipped back
    outside the landmark's own window -- something raw's per-lick position check would reject.
    So each candidate frame is also required to have position within [lm_start, lm_end]."""
    session = get_data_lm_idx(session)
    licked_lms = np.zeros(len(session['all_lms']))
    rewarded_lms = np.zeros(len(session['all_lms']))
    if 'thresholded_licks' in session:
        licks = np.where(session['thresholded_licks']>0)[0]
    else:
        licks = np.where(session['licks']>0)[0]
    rewards = session['rewards']
    for i in range(len(session['all_lms'])):
        lm = np.where(session['data_lm_idx'] == i+1)[0]
        lm_start, lm_end = session['landmarks'][i]
        lm = lm[(session['position'][lm] >= lm_start) & (session['position'][lm] <= lm_end)]
        target_ix = lm
        # Licks only count at/after the landmark's release event, as in raw calc_hit_fa: the window
        # starts LM_offset before the logged release position, and licks in that stretch (before
        # release fires) were ~95% of processed-vs-raw disagreements (holography cohort1, all
        # sessions). Release fires when the mouse first crosses the release position, so the
        # release frame is the visit's first frame at/after that position, and licks count from
        # that frame on -- by frame ORDER, not by each frame's own position: a mouse stopped at
        # the reward drifts back 0.1-0.3 units past the release position while still licking,
        # which raw (time-based) counts and a per-frame position test wrongly dropped.
        lick_ix = target_ix
        if 'lm_release_pos' in session and len(target_ix):
            reached = target_ix[session['position'][target_ix] >= session['lm_release_pos'][i]]
            release_frame = reached[0] if len(reached) else target_ix[np.argmax(session['position'][target_ix])]
            lick_ix = target_ix[target_ix >= release_frame]
        target_licks = np.intersect1d(lick_ix, licks)
        target_rewards = np.intersect1d(target_ix, rewards)

        if len(target_licks) > 0:
            licked_lms[i] = 1
        else:
            licked_lms[i] = 0

        if len(target_rewards) > 0:
            rewarded_lms[i] = 1
        else:
            rewarded_lms[i] = 0

    session['licked_lms'] = licked_lms
    session['rewarded_lms'] = rewarded_lms

    return session


def get_reward_idx(session):
    # Ensure mouse has left last rewarded landmark 
    reward_idx = session['rewards']
    if session['all_landmarks'][-1,1] < session['position'][reward_idx[-1]]:  
        reward_idx = reward_idx[0:-1]  
        print('Mouse did not leave the last rewarded landmark. Removing landmark...')

    session['reward_idx'] = reward_idx

    return session 


def calc_acceleration(session, funcimg_frame_rate=45):
    # get acceleration 
    acceleration = gaussian_filter1d(np.gradient(session['speed'], 1/funcimg_frame_rate).reshape(1, -1), sigma=10)

    session['acceleration'] = acceleration[0]

    return session


def calculate_frame_lick_rate(session):
    """Get lick rate per frame as a sliding window"""
    
    # Calculate lick rate as the mean number of licks over sliding window
    window = 100 # frames
    lick_rate = np.zeros(len(session['position']))
    for i in range(len(session['position'])-window):
        lick_num = len(np.where((session['licks_idx'] > i) & (session['licks_idx'] < i+window))[0])
        lick_rate[i] = lick_num / window
    
    session['frame_lick_rate'] = lick_rate

    return session


def get_lm_entry_exit(session):
    '''Find data idx closest to landmark entry and exit.'''

    positions = session['position']

    lm_entry_idx = []
    lm_exit_idx = []

    if np.abs(positions[0] - session['landmarks'][-1,1]) < np.abs(positions[0] - session['landmarks'][0,0]):
        search_start = np.where(positions <= session['landmarks'][0,0])[0][-1]  # the mouse accidentally moved backwards first
    else: 
        search_start = 0

    # restrict to visited landmarks (see get_lms_visited) -- later ones never appear in the data
    visited = session['landmarks'][:len(session['all_lms'])] if 'all_lms' in session else session['landmarks']
    for lm_start in visited[:,0]:
        lm_entry_idx.append(np.where(positions[search_start:] >= lm_start)[0][0] + search_start)

    for lm_end in visited[:,1]:
        lm_exit_idx.append(np.where(positions[search_start:] <= lm_end)[0][-1] + search_start)

    return np.array(lm_entry_idx), np.array(lm_exit_idx)


def calc_conditional_probs_npz(session):

    lm_ids = session['all_lms']
    goals = session['goal_ids']
    licked_all = session['licked_lms']
    rewarded_all = session['rewarded_lms']

    transition_prob = np.zeros((np.unique(goals).shape[0], np.unique(lm_ids).shape[0]))
    control_prob = np.zeros((np.unique(goals).shape[0], np.unique(lm_ids).shape[0]))
    ideal_prob = np.zeros((np.unique(goals).shape[0], np.unique(lm_ids).shape[0]))
    licked_lm_ix = np.where(licked_all == 1)[0]
    all_lms = np.concatenate([lm_ids]* (licked_all.shape[0] // lm_ids.shape[0] + 1))[:licked_all.shape[0]]
    controlled_lm_ix = np.where(np.isin(all_lms, goals))[0]
    was_target = np.zeros_like(all_lms)
    for i in range(all_lms.shape[0]):
        if all_lms[i] in goals:
            match_id = goals.index(all_lms[i])
            was_target[i] = match_id + 1  #start from 1

    for g in range(np.unique(goals).shape[0]):
        goal = goals[g]
        rewards = np.intersect1d(np.where(rewarded_all == 1)[0],np.where(all_lms == goal)[0])
        for i,reward in enumerate(rewards):
            if i == len(rewards)-1:
                break
            next_lick_index = licked_lm_ix[licked_lm_ix > reward][0]
            next_control_index = controlled_lm_ix[controlled_lm_ix > reward][0]
            next_lm = all_lms[next_lick_index].astype(int)
            next_control_lm = all_lms[next_control_index].astype(int)
            transition_prob[g,next_lm] += 1
            control_prob[g,next_control_lm] += 1

    for g in range(np.unique(goals).shape[0]):
        next_goal = goals[g+1] if g+1 < len(goals) else goals[0]
        ideal_prob[g,next_goal] += 1
    
    session['transition_prob'] = transition_prob
    session['control_prob'] = control_prob
    session['ideal_prob'] = ideal_prob

    return session


def calc_laps_needed(ses_settings):

    goals,lm_ids = parse_stable_goal_ids(ses_settings)
    laps_needed = 1

    for i in range(len(goals)-1):
        if goals[i+1] - goals[i] < 0:
            laps_needed += 1
    if goals[0] - goals[-1] > 0:
        laps_needed -= 1

    return laps_needed


def divide_laps(sess_dataframe, ses_settings):
    # Divide the session dataframe into laps based on the position and corridor length

    corridor_length = calculate_corr_length(ses_settings)
    num_laps = int(np.ceil(sess_dataframe['Position'].max() / corridor_length))

    #for each position, determine which lap it belongs to
    sess_dataframe['Lap'] = (sess_dataframe['Position'] // corridor_length).astype(int)

    return num_laps, sess_dataframe


def calc_hit_fa(sess_dataframe,ses_settings):
    trial = get_trial_settings(ses_settings)
    lm_size = trial['landmarks'][0][0]['size']

    lick_position, lick_times, reward_times, reward_positions, release_df = get_event_parsed(sess_dataframe, ses_settings)

    rew_odour, rew_texture, non_rew_odour, non_rew_texture = parse_rew_lms(ses_settings)

    target_positions, distractor_positions, target_id, distractor_id, was_target, lm_id = find_targets_distractors(sess_dataframe, ses_settings)

    licked_target = np.zeros(len(target_positions))
    for idx, pos in enumerate(target_positions):
        if np.any((lick_position > pos) & (lick_position < (pos + lm_size))):
            licked_target[idx] = 1

    licked_distractor = np.zeros(len(distractor_positions))
    for idx, pos in enumerate(distractor_positions):
        if np.any((lick_position > pos) & (lick_position < (pos + lm_size))):
            licked_distractor[idx] = 1

    if 'LM_Count' in sess_dataframe.columns:
        LM_offset = 3
    else:
        LM_offset = 0
    licked_all = np.zeros(len(release_df))
    rewarded_all = np.zeros(len(release_df))
    release_positions = release_df['Position'].to_numpy()
    for idx, pos in enumerate(release_positions):
        #only take into account licks/rewards that came later than the release
        licks = lick_position[lick_times >= release_df.index[idx]]
        rewards = reward_positions[reward_times >= release_df.index[idx]]
        #compare licks/rewards to position window (the LM position and logged position are offset by 3)
        if np.any((licks > (pos - LM_offset)) & (licks < (pos - LM_offset + lm_size))):
           licked_all[idx] = 1
        if np.any((rewards > (pos - LM_offset)) & (rewards < (pos - LM_offset + lm_size))):
           rewarded_all[idx] = 1

    hit_rate = np.sum(licked_target) / len(licked_target) 
    fa_rate = np.sum(licked_distractor) / len(licked_distractor) 
    #adjust hit rate and fa rate to avoid infinity in d-prime calculation
    if hit_rate == 1:
        hit_rate = 0.99
    if hit_rate == 0:
        hit_rate = 0.01
    if fa_rate == 1:
        fa_rate = 0.99
    if fa_rate == 0:
        fa_rate = 0.01

    d_prime = np.log10(hit_rate/(1-hit_rate)) - np.log10(fa_rate/(1-fa_rate))

    return hit_rate, fa_rate,d_prime, licked_target, licked_distractor, licked_all,rewarded_all


def give_state_id(sess_dataframe, ses_settings):
    # one column per landmark: n_landmarks comes from the session config, not a hardcoded 10
    # (a 10-column reshape misaligns the lap rows for e.g. the 9-landmark seq2 sessions)
    n_landmarks = len(parse_stable_goal_ids(ses_settings)[1])

    goals,lm_ids = parse_stable_goal_ids(ses_settings)
    laps_needed = calc_laps_needed(ses_settings)
    hit_rate, fa_rate, d_prime, licked_target, licked_distractor, licked_all, rewarded_all = calc_hit_fa(sess_dataframe,ses_settings)
    if rewarded_all.shape[0] % n_landmarks != 0:
        #extend the array to make it divisible by n_landmarks
        rewarded_all = np.pad(rewarded_all, (0, n_landmarks - (rewarded_all.shape[0] % n_landmarks)), 'constant')
    rewarded_all_reshaped = rewarded_all.reshape(np.round(rewarded_all.shape[0] / n_landmarks).astype(int), n_landmarks)

    num_lms = len(lm_ids)

    # divide_laps' num_laps return is no longer used below (see loop-bound comment), but the
    # call itself still has to happen -- it mutates sess_dataframe in place, adding the 'Lap'
    # column other functions in this module (e.g. calc_speed_per_lap) read afterwards.
    _, sess_dataframe = divide_laps(sess_dataframe, ses_settings)

    state_id = np.zeros(len(rewarded_all_reshaped), dtype=int)
    state_id[0] = 0
    # Loop bound must be len(state_id), not divide_laps' num_laps (ceil(position/tunnel_
    # length)): that position-based estimate counts a final partial lap the mouse entered but
    # didn't finish, which rewarded_all_reshaped (built from actual landmark-visit/reward
    # events, see calc_hit_fa) doesn't have a row for -- using it here overruns state_id by
    # one or more rows whenever that happens.

    if laps_needed == 2:
        flips = np.where(np.diff(goals) < 0)[0]
        if len(flips) == 2:
            defining_goal_1 = goals[flips[0]]
            defining_goal_2 = goals[flips[1]]
        else:
            defining_goal_1 = goals[flips[0]]
            if goals[-1] - goals[0] > 0:
                defining_goal_2 = goals[-1]
            else:
                defining_goal_2 = goals[2]

        for i in range(0, len(state_id)-1):
            if rewarded_all_reshaped[i,defining_goal_1] == 1:
                state_id[i+1] = 1

            if state_id[i]==1 and rewarded_all_reshaped[i,defining_goal_2] == 1:
                state_id[i+1] = 0
            elif state_id[i]==1 and rewarded_all_reshaped[i,defining_goal_2] == 0:
                state_id[i+1] = state_id[i]

    elif laps_needed == 3:
        flips = np.where(np.diff(goals) < 0)[0]
        if len(flips) == 3:
            defining_goal_1 = goals[flips[0]]
            defining_goal_2 = goals[flips[1]]
            defining_goal_3 = goals[flips[2]]
        else:
            defining_goal_1 = goals[flips[0]]
            defining_goal_2 = goals[flips[1]]
            if goals[-1] - goals[0] > 0:
                defining_goal_3 = goals[-1]
            else:
                defining_goal_3 = goals[2]

        for i in range(0, len(state_id)-1):
            if rewarded_all_reshaped[i,defining_goal_1] == 1:
                state_id[i+1] = 1

            if state_id[i]==1 and rewarded_all_reshaped[i,defining_goal_2] == 1:
                state_id[i+1] = 2
            elif state_id[i]==1 and rewarded_all_reshaped[i,defining_goal_2] == 0:
                state_id[i+1] = state_id[i]
            elif state_id[i]==2 and rewarded_all_reshaped[i,defining_goal_3] == 1:
                state_id[i+1] = 0
            elif state_id[i]==2 and rewarded_all_reshaped[i,defining_goal_3] == 0:
                state_id[i+1] = state_id[i]

    return state_id


def give_state_id_npz(session,ses_settings):
    goals = session['goal_ids']
    laps_needed = calc_laps_needed(ses_settings)
    rewarded_all = session['rewarded_lms']
    n_landmarks = session['num_landmarks']
    if rewarded_all.shape[0] % n_landmarks != 0:
        #extend the array to make it divisible by n_landmarks
        rewarded_all = np.pad(rewarded_all, (0, n_landmarks - (rewarded_all.shape[0] % n_landmarks)), 'constant')
    rewarded_all_reshaped = rewarded_all.reshape(np.round(rewarded_all.shape[0] / n_landmarks).astype(int), n_landmarks)

    state_id = np.zeros(len(rewarded_all_reshaped), dtype=int)
    state_id[0] = 0
    # Loop bound must be len(state_id), not session['num_laps'] (ceil(position/tunnel_length),
    # from get_lap_idx): that position-based estimate counts a final partial lap the mouse
    # entered but didn't finish, which rewarded_all_reshaped (built from actually-completed
    # landmark visits, see get_lms_visited/get_licks_rewards_npz) doesn't have a row for --
    # using it here overruns state_id by one or more rows whenever that happens.

    if laps_needed == 2:
        flips = np.where(np.diff(goals) < 0)[0]
        if len(flips) == 2:
            defining_goal_1 = goals[flips[0]]
            defining_goal_2 = goals[flips[1]]
        else:
            defining_goal_1 = goals[flips[0]]
            if goals[-1] - goals[0] > 0:
                defining_goal_2 = goals[-1]
            else:
                defining_goal_2 = goals[2]

        for i in range(0, len(state_id)-1):
            if rewarded_all_reshaped[i,defining_goal_1] == 1:
                state_id[i+1] = 1

            if state_id[i]==1 and rewarded_all_reshaped[i,defining_goal_2] == 1:
                state_id[i+1] = 0
            elif state_id[i]==1 and rewarded_all_reshaped[i,defining_goal_2] == 0:
                state_id[i+1] = state_id[i]

    elif laps_needed == 3:
        flips = np.where(np.diff(goals) < 0)[0]
        if len(flips) == 3:
            defining_goal_1 = goals[flips[0]]
            defining_goal_2 = goals[flips[1]]
            defining_goal_3 = goals[flips[2]]
        else:
            defining_goal_1 = goals[flips[0]]
            defining_goal_2 = goals[flips[1]]
            if goals[-1] - goals[0] > 0:
                defining_goal_3 = goals[-1]
            else:
                defining_goal_3 = goals[2]

        for i in range(0, len(state_id)-1):
            if rewarded_all_reshaped[i,defining_goal_1] == 1:
                state_id[i+1] = 1

            if state_id[i]==1 and rewarded_all_reshaped[i,defining_goal_2] == 1:
                state_id[i+1] = 2
            elif state_id[i]==1 and rewarded_all_reshaped[i,defining_goal_2] == 0:
                state_id[i+1] = state_id[i]
            elif state_id[i]==2 and rewarded_all_reshaped[i,defining_goal_3] == 1:
                state_id[i+1] = 0
            elif state_id[i]==2 and rewarded_all_reshaped[i,defining_goal_3] == 0:
                state_id[i+1] = state_id[i]

    session['laps_needed'] = laps_needed
    session['state_id'] = state_id
    session['num_laps'] = len(state_id)

    return session


def analyse_npz_sequences(mouse,session_id, behav_root, stage, world='stable'):
    '''Wrapper for session analysis for sequence sessions (>T6)'''

    session_path = find_base_path(mouse, session_id, behav_root)
    ses_settings, _ = load_settings(session_path)
    behav_data = load_session_npz(str(session_path))
    with open(list((session_path / 'behav').glob('*.pkl'))[0], 'rb') as f:
        sess_dataframe = pickle.load(f)

    session = create_session_struct_npz(behav_data, ses_settings, world=world)
    session = get_landmark_positions(session, sess_dataframe, ses_settings)
    session = get_goal_positions(session, sess_dataframe, ses_settings)

    session['mouse'] = mouse
    session['session_id'] = session_id
    # session['date'] = date
    session['stage'] = stage
    session['world'] = world
    if 'initialCorridorOffset' in ses_settings:
        session['initialCorridorOffset'] = ses_settings['initialCorridorOffset']

    save_path = Path(session_path) / 'analysis'
    save_path.mkdir(parents=True, exist_ok=True)
    session['save_path'] = save_path
    
    session = get_lap_idx(session)
    session = get_lm_idx(session)
    session = get_licks_idx(session, lick_threshold=True) # thresholding is also performed here
    session = get_licks_per_lap(session)
    session = get_lms_visited(session, sess_dataframe, ses_settings)
    session = get_licks_rewards_npz(session)
    # session = get_active_goal(session)
    session = get_reward_idx(session)
    session = calc_acceleration(session)
    session = calculate_frame_lick_rate(session)
    session['lm_entry'],session['lm_exit'] = get_lm_entry_exit(session)
    if len(np.unique(session['goal_ids'])) > 1:
        # see parse_session_functions_cohort3.analyse_npz_sequences for why this is skipped
        # for single-goal (shaping) sessions.
        session = calc_conditional_probs_npz(session)
    session = give_state_id_npz(session,ses_settings)

    if not "test_landmark_id" in session.keys():
        session["test_landmark_id"] = None

    print('Number of laps = ', session['num_laps'])
    
    return session


def calc_goal_progress(session, bins=5):
    '''Create a goal progress vector'''
    
    binned_goal_progress = np.zeros(len(session['position'])) 

    if session['test_landmark_id'] is not None: 
        reward_ix = np.sort(np.concatenate([session['reward_idx'], session['test_rew_idx']])).astype(int)
    else:
        reward_ix = session['reward_idx']

    # first trial 
    phase_frames = np.arange(0, reward_ix[0])
    bin_edges = np.linspace(0, reward_ix[0], bins+1)
    bin_ix = np.digitize(phase_frames, bin_edges)
    binned_goal_progress[phase_frames] = bin_ix

    # intermediate trials
    for i in range(len(reward_ix)-1):
        phase_frames = np.arange(reward_ix[i], reward_ix[i+1])
        bin_edges = np.linspace(reward_ix[i], reward_ix[i+1], bins+1)
        bin_ix = np.digitize(phase_frames, bin_edges)
        binned_goal_progress[phase_frames] = bin_ix

    # last trial 
    phase_frames = np.arange(reward_ix[-1], len(session['position']))
    bin_edges = np.linspace(reward_ix[-1], len(session['position']), bins+1)
    bin_ix = np.digitize(phase_frames, bin_edges)
    binned_goal_progress[phase_frames] = bin_ix
    
    return binned_goal_progress


def get_corr_transitions_cohort3(session, correct_only=True):

   licked_lm_ix = np.where(session['licked_lms'] == 1)[0]
   reward_lm_vector = session['rewarded_lms']
   lm_sequence = session['all_lms']
   goal_values = session['goal_ids']   
   # 0-indexed visit id for every recorded reward frame (see docstring above).
   reward_visit_id = session['lm_idx'][session['rewards']] - 1   
   correct_transitions = []
   for g, goal in enumerate(goal_values):
      nth_reward = np.intersect1d(np.where(reward_lm_vector == 1)[0], np.where(lm_sequence == goal)[0])
      next_goal = goal_values[g + 1] if g + 1 < len(goal_values) else goal_values[0]
      for i in range(len(nth_reward) - 1):
         if correct_only:
            after = licked_lm_ix[licked_lm_ix > nth_reward[i]]
            if len(after) == 0:
               continue
            next_lm = lm_sequence[after[0]]
            if next_lm != next_goal:
               continue
         else:
            next_lm = next_goal # unverified: label with the expected next goal anyway   
         start_matches = np.where(reward_visit_id == nth_reward[i])[0]
         if len(start_matches) == 0:
            continue
         start_ix = start_matches[0]
         start_rew_frame = session['rewards'][start_ix]
         end_rew_frame = (session['rewards'][start_ix + 1] if start_ix + 1 < len(session['rewards'])
                         else session['rewards'][-1])
         correct_transitions.append((goal, next_lm, start_rew_frame, end_rew_frame))   
   session['correct_transitions'] = correct_transitions
   return session   

# %%
