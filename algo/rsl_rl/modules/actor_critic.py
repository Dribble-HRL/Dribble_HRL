#  Copyright 2021 ETH Zurich, NVIDIA CORPORATION
#  SPDX-License-Identifier: BSD-3-Clause


from __future__ import annotations

import torch
import torch.nn as nn
from torch.distributions import Normal, Categorical


class ActorCritic(nn.Module):
    is_recurrent = False

    def __init__(
        self,
        num_actor_obs,
        num_critic_obs,
        num_actions,
        num_policy_idx,
        command_dim,
        actor_hidden_dims=[256, 256, 256],
        critic_hidden_dims=[256, 256, 256],
        activation="elu",
        init_noise_std=1.0,
        policy_init_noise_std = 0.1,
        command_init_noise_std = 1.0,
        **kwargs,
    ):
        if kwargs:
            print(
                "ActorCritic.__init__ got unexpected arguments, which will be ignored: "
                + str([key for key in kwargs.keys()])
            )
        super().__init__()
        activation = get_activation(activation)

        mlp_input_dim_a = num_actor_obs
        mlp_input_dim_c = num_critic_obs
        # Policy
        actor_layers = []
        actor_layers.append(nn.Linear(mlp_input_dim_a, actor_hidden_dims[0]))
        actor_layers.append(activation)
        # for layer_index in range(len(actor_hidden_dims)):
        #     if layer_index == len(actor_hidden_dims) - 1:
        #         actor_layers.append(nn.Linear(actor_hidden_dims[layer_index], num_actions))
        #     else:
        #         actor_layers.append(nn.Linear(actor_hidden_dims[layer_index], actor_hidden_dims[layer_index + 1]))
        #         actor_layers.append(activation)
        for layer_index in range(len(actor_hidden_dims) - 1):
            actor_layers.append(nn.Linear(actor_hidden_dims[layer_index], actor_hidden_dims[layer_index + 1]))
            actor_layers.append(activation)
        self.actor_base = nn.Sequential(*actor_layers)

        self.policy_head = nn.Sequential(
            nn.Linear(actor_hidden_dims[-1], num_policy_idx),
            nn.Softmax(dim=-1)
        )
        self.command_head = nn.Sequential(
            nn.Linear(actor_hidden_dims[-1], command_dim),
            nn.Tanh()
        )

        # Value function
        critic_layers = []
        critic_layers.append(nn.Linear(mlp_input_dim_c, critic_hidden_dims[0]))
        critic_layers.append(activation)
        for layer_index in range(len(critic_hidden_dims)):
            if layer_index == len(critic_hidden_dims) - 1:
                critic_layers.append(nn.Linear(critic_hidden_dims[layer_index], 1))
            else:
                critic_layers.append(nn.Linear(critic_hidden_dims[layer_index], critic_hidden_dims[layer_index + 1]))
                critic_layers.append(activation)
        self.critic = nn.Sequential(*critic_layers)

        print(f"Actor Base MLP: {self.actor_base}")
        print(f"Policy Head: {self.policy_head}")
        print(f"Command Head: {self.command_head}")
        print(f"Critic MLP: {self.critic}")

        # Action noise
        # self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))        
        self.command_std = nn.Parameter(command_init_noise_std * torch.ones(command_dim))
        
        self.policy_index_dist = None
        self.command_dist = None
        
        # disable args validation for speedup
        Normal.set_default_validate_args = False

        # seems that we get better performance without init
        # self.init_memory_weights(self.memory_a, 0.001, 0.)
        # self.init_memory_weights(self.memory_c, 0.001, 0.)

    @staticmethod
    # not used at the moment
    def init_weights(sequential, scales):
        [
            torch.nn.init.orthogonal_(module.weight, gain=scales[idx])
            for idx, module in enumerate(mod for mod in sequential if isinstance(mod, nn.Linear))
        ]

    def reset(self, dones=None):
        pass

    def forward(self):
        raise NotImplementedError

    @property
    def action_mean(self):
        # max_index = torch.argmax(self.policy_index_dist.probs, dim=-1, keepdim=True)
        # command_mean = self.command_dist.mean
        # return torch.cat((max_index, command_mean), dim=-1)
        return self.command_dist.mean

    @property
    def action_std(self):
        # a = torch.zeros(self.command_dist.stddev.shape[0], self.command_dist.stddev.shape[1]+1)
        # return a
        return self.command_dist.stddev

    @property
    def entropy(self):
        policy_index_entropy = self.policy_index_dist.entropy()
        command_entropy = self.command_dist.entropy().sum(dim=-1)
        return command_entropy + policy_index_entropy

    def update_distribution(self, observations):
        base_output = self.actor_base(observations)
        policy_output = self.policy_head(base_output)
        command_output = self.command_head(base_output)
                
        self.policy_index_dist = Categorical(policy_output)
        self.command_dist = Normal(command_output, command_output * 0.0 + self.command_std)
        

    def act(self, observations, **kwargs):
        self.update_distribution(observations)
        policy_index = self.policy_index_dist.sample()
        command = self.command_dist.sample()
        return torch.cat((policy_index.unsqueeze(1), command), dim=-1)
        

    def get_actions_log_prob(self, actions):
        # policy_index_log_prob = self.policy_index_dist.log_prob(actions[:,0].long())
        # command_log_prob = self.command_dist.log_prob(actions[:,1:]).sum(dim=-1)
        # return policy_index_log_prob + command_log_prob
        
        # use dynamic weights to calculate the log prob
        policy_indices = actions[:,0].long()  # (b,)
        command_actions = actions[:,1:]  # (b,5)
        policy_logprob = self.policy_index_dist.log_prob(policy_indices)  # (b,)
                
        policy_probs = self.policy_index_dist.probs  # (b,4)
        dribble_prob = torch.sum(policy_probs[:, 0:2], dim=-1)  # (b,)
        locomotion_prob = torch.sum(policy_probs[:, 2:4], dim=-1)  # (b,)
        
        dribble_actions = command_actions[:, 0:2]  # (b,2)
        locomotion_actions = command_actions[:, 2:5]  # (b,3)
        
        command_mu = self.command_dist.mean  # (B,5)
        command_std = self.command_dist.stddev  # (B,5)

        dribble_dist = Normal(command_mu[:, 0:2], command_std[:, 0:2])
        locomotion_dist = Normal(command_mu[:, 2:5], command_std[:, 2:5])

        dribble_logprob = dribble_dist.log_prob(dribble_actions).sum(dim=-1)
        locomotion_logprob = locomotion_dist.log_prob(locomotion_actions).sum(dim=-1)
        
        command_logprob = dribble_prob*dribble_logprob + locomotion_prob*locomotion_logprob

        return policy_logprob + command_logprob
    

    def act_inference(self, observations):
        base_output = self.actor_base(observations)
        policy_output = self.policy_head(base_output)
        command_output = self.command_head(base_output)
        policy_index_output = torch.argmax(policy_output, dim=-1, keepdim=True)
        
        return torch.cat((policy_index_output, command_output), dim=-1)


    def evaluate(self, critic_observations, **kwargs):
        value = self.critic(critic_observations)
        return value


def get_activation(act_name):
    if act_name == "elu":
        return nn.ELU()
    elif act_name == "selu":
        return nn.SELU()
    elif act_name == "relu":
        return nn.ReLU()
    elif act_name == "crelu":
        return nn.CReLU()
    elif act_name == "lrelu":
        return nn.LeakyReLU()
    elif act_name == "tanh":
        return nn.Tanh()
    elif act_name == "sigmoid":
        return nn.Sigmoid()
    else:
        print("invalid activation function!")
        return None
