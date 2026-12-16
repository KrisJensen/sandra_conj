
gp_vel = goal_progress[1:] - goal_progress[:-1] # per frame
gp_vel[gp_vel < 0] = bins - gp_vel[gp_vel < 0]
gp_vel = gaussian_filter1d(gp_vel, smooth)

