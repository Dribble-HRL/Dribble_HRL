from rsl_rl.config.base_config import BaseConfig

class RSL_Config(BaseConfig):
    runner_class_name = "OnPolicyRunner"
    seed = 1
    
    class algorithm:
        class_name = 'PPO'
        # training parameters
        # -- value function
        value_loss_coef = 1.0
        clip_param = 0.2
        use_clipped_value_loss = True
        # -- surrogate loss
        desired_kl = 0.01  # 0.01, None
        entropy_coef = 0.01
        gamma = 0.99
        lam = 0.95
        max_grad_norm = 1.0
        # -- training
        learning_rate = 0.001
        num_learning_epochs = 5
        num_mini_batches = 4  # mini batch size = num_envs * num_steps / num_mini_batches
        schedule = "adaptive"  # adaptive, fixed

    class policy:
        # class_name = 'ActorCriticRecurrent'
        class_name = 'ActorCritic'
        # for MLP i.e. `ActorCritic`
        activation = "elu"
        actor_hidden_dims = [512, 256, 128]
        critic_hidden_dims = [512, 256, 128]
        # actor_hidden_dims = [128, 64]
        # critic_hidden_dims = [128, 64]
        init_noise_std = 1.0
        policy_init_noise_std = 0.01
        command_init_noise_std = 0.2
        # For `ActorCriticRecurrent`, uncomment below lines
        rnn_type = None
        # rnn_type = "gru"   # lstm, gru
        # rnn_hidden_size = 128
        # rnn_num_layers = 1
        # -- policy head
        num_policy_idx = 4
        # -- command head
        command_dim = 5

    class runner:
        num_steps_per_env = 24  # number of steps per environment per iteration
        max_iterations = 1500  # number of policy updates
        empirical_normalization = False
        # -- logging parameters
        save_interval = 50  # check for potential saves every `save_interval` iterations
        experiment_name = "walking_experiment"
        run_name = ""
        # -- logging writer
        logger = "wandb"  # tensorboard, neptune, wandb
        # neptune_project = "legged_gym"
        wandb_project = "Dribble-MoE"
        # -- load and resuming
        resume = False
        load_run = -1  # -1 means load latest run
        resume_path = None  # updated from load_run and checkpoint
        checkpoint = -1  # -1 means load latest checkpoint
        # -- new
        log_freq = 10  # for watch actor_critic
        save_video_interval = 500
        
        multi_step = True
