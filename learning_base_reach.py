from stable_baselines3 import PPO
import gymnasium as gym
import gymnasium_robotics
import numpy as np
import mujoco
from gymnasium import spaces

gym.register_envs(gymnasium_robotics)

# ✅ Base 위치 조정 Wrapper
class BasePositionWrapper(gym.Wrapper):
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)

        model = self.unwrapped.model
        data = self.unwrapped.data

        base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "robot0:base_link")
        model.body_pos[base_id] = np.array([0.7, 0.75, 0.0])  # 원하는 base 위치로 이동
        mujoco.mj_forward(model, data)

        return obs, info

# ✅ Action 범위 조정 Wrapper
class ActionRangeWrapper(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        self.action_space = spaces.Box(low=-2.0, high=2.0, shape=(4,), dtype=np.float32)

    def step(self, action):
        # Clip to [-2, 2]
        action = np.clip(action, -2.0, 2.0)
        return self.env.step(action)

def train_fetchreach():
    env = gym.make("FetchReachDense-v3")
    env = BasePositionWrapper(env)
    env = ActionRangeWrapper(env)


    model = PPO("MultiInputPolicy", env, verbose=1)
    model.learn(total_timesteps=40_000)
    model.save("ppo_fetchreach_base_custom")
    print("✅ base policy 학습 완료 및 저장 (base pos + action range 반영)")

if __name__ == "__main__":
    train_fetchreach()
