class Observation_recorder:
    def __init__(self, policy_selector, base_filename="./record/record"):
        self.first_call = True
        self.policy_selector = policy_selector
        self.filename = f"{self.filename}_{self.policy_selector}.txt"

    def record_obs(self, obs, action):
        mode = "w" if self.first_call else "a"
        self.first_call = False

        obs = obs.cpu().numpy()
        action = action.cpu().numpy()
        if self.policy_selector == 'dexdribbler_policy':
            sensor_info = {
                "projected_gravity": obs[0:3],
                "dof_pos": obs[3:15],
                "dof_vel": obs[15:27],
                "last_actions": obs[27:39],
                "gait_sin_indict": obs[39:43],
                "body_yaw": obs[43],
                "ball_states_p": obs[44:47],
                "command": obs[47:],
            }
        elif self.policy_selector == 'dribblebot':
            pass
        elif self.policy_selector == 'walk_these_ways':
            sensor_info = {
                "projected_gravity": obs[0:3],
                "command_lin_vel": obs[3:5],
                "command_ang_vel": obs[5],
                "body_height": obs[6],
                "gait_freq": obs[7],
                "phases": obs[8],
                "offsets": obs[9],
                "bounds": obs[10],
                "durations": obs[11],
                "footswing_height": obs[12],
                "body_pitch": obs[13],
                "body_roll": obs[14],
                "stance_width": obs[15],
                "stance_length": obs[16],
                "aux_reward": obs[17],
                "dof_pos": obs[18:30],
                "dof_vel": obs[30:42],
                "last_action": obs[42:54],
                "last_two_action": obs[54:66],
                "clock_input": obs[66:70],
            }

        with open(self.filename, mode) as file:
            for sensor_name, sensor_values in sensor_info.items():
                file.write(f"{sensor_name}: {sensor_values}\n")
            file.write("-" * 20 + "\n")
            file.write(f"Action: {action}")
            file.write("-" * 80 + "\n")