import torch
import numpy as np

class Logger:
    def __init__(self, wrapper, env):
        self.wrapper = wrapper
        self.env = env

    def populate_log(self, env_ids, extras):

        extras["log"] = {}
        log = extras["log"]
        
        if self.wrapper.cfg.commands.curriculum:
            command_ranges = self.wrapper.command_ranges
            log["curriculum/min_command_x_vel"] = command_ranges.ball_vel_x[0]
            log["curriculum/max_command_x_vel"] = command_ranges.ball_vel_x[1]
            log["curriculum/min_command_y_vel"] = command_ranges.ball_vel_y[0]
            log["curriculum/max_command_y_vel"] = command_ranges.ball_vel_y[1]
            
            # log["curriculum/rew_dribbling_ball_vel_per_step"] =  torch.mean(self.wrapper.episode_sums["dribbling_ball_vel"][env_ids]) / (self.wrapper.max_episode_length * self.wrapper.cfg.reward_scales.dribbling_ball_vel + 1e-8)
            # log["curriculum/rew_dribbling_ball_vel_norm_per_step"] =  torch.mean(self.wrapper.episode_sums["dribbling_ball_vel_norm"][env_ids]) / (self.wrapper.max_episode_length * self.wrapper.cfg.reward_scales.dribbling_ball_vel_norm + 1e-8)
            log["curriculum/rew_dribbling_ball_vel_angle_per_step"] =  torch.mean(self.wrapper.episode_sums["dribbling_ball_vel_angle"][env_ids]) / (self.wrapper.max_episode_length * self.wrapper.cfg.reward_scales.dribbling_ball_vel_angle + 1e-8)
            
        if len(env_ids) > 0:
            for key in self.wrapper.episode_sums.keys():
                log['reward/' + key] = torch.mean(
                    self.wrapper.episode_sums[key][env_ids])
                self.wrapper.episode_sums[key][env_ids] = 0.
            
        if self.env.cfg.terrain.curriculum:
            log["curriculum/terrain_level"] = torch.mean(
                self.env.terrain_levels.float())
        
        extras["time_outs"] = self.env.time_out_buf
        
        return extras