from configs import RunConfig, SyntheticGradientConfig, TrainConfig
from datahandling.datasets.configs import EpisodeStreamConfig
from environments.configs import XMazeConfig
from models.DTi.Config import DTi_Config
from models.TBD.Config import TBD_Config
from train import train

def make_config(id: int) -> RunConfig:

    model_config = DTi_Config(
            context_len=5,
            layers=3,
            heads=1,
            embed_dim=32,
            time_embed='global_sinusoidal',
            titan_layers=[1],
            num_persistent=1,
            mini_batch_size=15,  # raw token count
            block_layout="sg_blocks",
            torch_compile=False
        )
    
    """
    model_config = TBD_Config(
            context_len=5,
            layers=3,
            heads=1,
            embed_dim=32,
            time_embed='global_sinusoidal',
            titan_layers=[1],
            num_persistent=1,
            mini_batch_size=15,  # raw token count
            block_layout="tbd_blocks",
            torch_compile=False,
            lr_T=1,
            lr_V=0.5,
            lr_R=1
        )
    """

    
    env_config = XMazeConfig(
        max_action=1,   # always 1
        max_ep_len=1000,
        reward_scaling=1,
        min_instructions=1,
        max_instructions=2,
        possible_instructions=2,
        min_corridor_len=11,    # 6
        max_corridor_len=12,    # 7
        episodes=64,            # 1000
        clip=None,
        encoding="onehot_repeat",
        instruction_every=1
    )

    train_config = TrainConfig(
        lr=1e-4,
        batches=6000,           # updates: an episode takes 2
        batch_size=64,
        seed=id,
        eval_seed=42,
        eval_every=100,
        eval_eps=15,
        target_return=0,
        grad_clip=1,
        device='cuda',
        do_wandb=True,
        project_name='tmaze_new',
        group_name='sgs',
        run_name=f'run_{id}',
        checkpoint_every=100,
        checkpoint_path=f'./checkpoints/run_{id}',
        resume_from=None,
        synthetic_grads=SyntheticGradientConfig(predictor="full")
    )

    dataset_config = EpisodeStreamConfig(
        workers=1,
        window_chunks=2         # 12 steps in chunks of 5: windows of steps 0-9 and 10-11, one cut
    )

    return RunConfig(model_config, env_config, dataset_config, train_config)


def run(id: int):
    train(make_config(id))
