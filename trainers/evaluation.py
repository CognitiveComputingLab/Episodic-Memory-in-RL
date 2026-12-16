import gymnasium as gym
from tqdm import tqdm

from configs import EnvConfig
from datahandling.sources.DataSource import DataSource
from environments.wrappers import ObsNormaliseWrapper, RewardScaleWrapper
from models import BaseModel


def make_eval_env(env_config: EnvConfig, source: DataSource, seed: int) -> gym.Env:
    """The environment as the model sees it in training: same observation normalisation and reward scale."""
    env = ObsNormaliseWrapper(env_config.get_env(), source.obs_mean(), source.obs_std())
    env = RewardScaleWrapper(env, env_config.reward_scaling)
    env.reset(seed=seed)
    return env


def evaluate(model: BaseModel, env: gym.Env, target_return: int, episodes: int) -> dict[str, float]:
    """Play whole episodes. The states the model carries for training are put back afterwards."""
    with model.preserved_state():
        returns = [model.sample(env, target_return)
                   for _ in tqdm(range(episodes), desc="Eval", unit="ep", position=1, leave=False)]
    return {
        "eval/mean_return": sum(returns) / len(returns),
        "eval/max_return": max(returns),
        "eval/min_return": min(returns),
    }
