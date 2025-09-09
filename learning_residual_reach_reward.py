import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from gymnasium.wrappers import RecordEpisodeStatistics
from stable_baselines3 import PPO
from torch.distributions import Normal
import gymnasium_robotics
import mujoco

gym.register_envs(gymnasium_robotics)

# ========== Residual Policy (Actor-Critic) ==========
class ActorCritic(nn.Module):
    def __init__(self, obs_dim, act_dim):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, 128), nn.Tanh(),
            nn.Linear(128, 64), nn.Tanh(),
            nn.Linear(64, act_dim),
            nn.Tanh()  # action 범위를 [-1, 1]로 제한
        )
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, 128), nn.Tanh(),
            nn.Linear(128, 64), nn.Tanh(),
            nn.Linear(64, 1)
        )
        # self.log_std = nn.Parameter(torch.zeros(act_dim))
        self.log_std = torch.tensor([-2.0] * act_dim) ## motion smooth

    def get_action(self, obs, deterministic=False):
        mean = self.actor(obs)
        std = torch.exp(self.log_std)
        dist = Normal(mean, std)
        action = mean if deterministic else dist.rsample()
        return action, dist.log_prob(action).sum(-1, keepdim=True)

    def evaluate_actions(self, obs, action):
        mean = self.actor(obs)
        std = self.log_std.exp().expand_as(mean)
        dist = Normal(mean, std)
        log_prob = dist.log_prob(action).sum(-1, keepdim=True)
        entropy = dist.entropy().sum(-1)
        value = self.critic(obs)
        return log_prob, entropy, value

# ========== Observation Processing ==========
def process_obs(obs):
    return np.concatenate([obs["observation"], obs["desired_goal"]], axis=-1)

# ========== Residual Wrapper ==========
class ResidualWrapper(gym.Wrapper):
    def __init__(self, env, base_policy, scale=0.2):
        super().__init__(env)
        self.base_policy = base_policy
        self.last_obs = None
        self.prev_residual_action = np.zeros(3)
        self.scale = scale  # residual 영향 줄이기 위한 scale

    def reset(self, **kwargs):
        # obs, info = self.env.reset(seed=35)
        obs, info = self.env.reset()
        model = self.unwrapped.model
        data = self.unwrapped.data
        base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "robot0:base_link")
        model.body_pos[base_id] = np.array([0.7, 0.75, 0.0])
        mujoco.mj_forward(model, data)
        self.prev_residual_action = np.zeros(3)
        self.last_obs = obs
        return obs, info

    def step(self, residual_action):
        base_action, _ = self.base_policy.predict(self.last_obs, deterministic=True)
        final_action = base_action.copy()
        # final_action[:3] += self.scale * residual_action
        final_action = np.clip(final_action, -2.0, 2.0).astype(np.float32)

        obs, _, terminated, truncated, info = self.env.step(final_action)

        main_reward = float(np.exp(-100 * np.sum((obs["achieved_goal"] - obs["desired_goal"]) ** 2)))
        smooth_penalty = 0.05 * np.sum((residual_action - self.prev_residual_action) ** 2)
        reward = main_reward - smooth_penalty

        self.prev_residual_action = residual_action.copy()

        transition = (process_obs(self.last_obs), residual_action, reward, process_obs(obs), terminated or truncated)
        self.last_obs = obs
        return obs, reward, terminated, truncated, info, transition

# ========== Replay Buffer ==========
class TransitionBuffer:
    def __init__(self):
        self.data = []

    def add(self, obs, act, log_prob, rew, next_obs, done):
        self.data.append((obs, act, log_prob, rew, next_obs, done))

    def sample_all(self):
        obs, act, logp, rew, next_obs, done = zip(*self.data)
        return (
            torch.tensor(np.array(obs), dtype=torch.float32),
            torch.tensor(np.array(act), dtype=torch.float32),
            torch.tensor(np.array(logp), dtype=torch.float32),
            torch.tensor(np.array(rew), dtype=torch.float32),
            torch.tensor(np.array(next_obs), dtype=torch.float32),
            torch.tensor(np.array(done), dtype=torch.float32),
        )

    def clear(self):
        self.data.clear()

# ========== PPO Update ==========
def ppo_update(policy, optimizer, buffer, clip_eps=0.2, vf_coef=0.5, ent_coef=0.01, epochs=4):
    obs, act, old_logp, rew, _, _ = buffer.sample_all()

    obs = obs.view(-1, obs.shape[-1])
    act = act.view(-1, act.shape[-1])
    old_logp = old_logp.view(-1, 1)
    rew = rew.view(-1, 1)  # <=== 핵심 수정

    with torch.no_grad():
        _, _, values = policy.evaluate_actions(obs, act)
        adv = rew - values

    for _ in range(epochs):
        logp, entropy, values = policy.evaluate_actions(obs, act)
        ratio = (logp - old_logp).exp()
        surr1 = ratio * adv
        surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
        policy_loss = -torch.min(surr1, surr2).mean()
        value_loss = nn.MSELoss()(values, rew)
        loss = policy_loss + vf_coef * value_loss - ent_coef * entropy.mean()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    print(f"✅ PPO updated. Loss: {loss.item():.4f}")
    buffer.clear()

# ========== 학습 ==========
def train_residual_policy():
    base_policy = PPO.load("ppo_fetchreach_base_custom.zip")
    # raw_env = gym.make("FetchReach-v3", render_mode="rgb_array", max_episode_steps=300)
    # raw_env = gym.make("FetchReach-v3", render_mode="human", max_episode_steps=300)
    raw_env = gym.make("FetchReach-v3", max_episode_steps=100, render_mode="human")
    wrapped_env = ResidualWrapper(raw_env, base_policy)
    env = RecordEpisodeStatistics(wrapped_env)

    obs_dim = process_obs(env.reset()[0]).shape[0]
    policy = ActorCritic(obs_dim, 3)
    optimizer = optim.Adam(policy.parameters(), lr=3e-4)
    buffer = TransitionBuffer()

    for episode in range(10000):  # 원하는 횟수로 조정
        obs, _ = env.reset()
        done = False
        while not done:
            obs_vec = process_obs(obs)
            obs_tensor = torch.tensor(obs_vec, dtype=torch.float32)
            with torch.no_grad():
                residual_action, logp = policy.get_action(obs_tensor)
                # residual_action, logp = policy.get_action(obs_tensor, deterministic=True)

            next_obs, reward, terminated, truncated, _, transition = env.env.step(residual_action.numpy())
            buffer.add(
                transition[0],        # obs
                transition[1],        # act
                logp.item(),          # log_prob ← 여기 핵심!
                transition[2],        # reward
                transition[3],        # next_obs
                transition[4]         # done
            )
            obs = next_obs
            done = terminated or truncated

            # print(reward)

        if buffer.data:
            ppo_update(policy, optimizer, buffer)

    torch.save(policy.state_dict(), "ppo_residual_policy.pth")
    print("✅ Residual policy 저장 완료")

# ========== 시각화 ==========
def visualize_combined_policy():
    base_policy = PPO.load("ppo_fetchreach_base_custom.zip")
    residual_policy = ActorCritic(13, 3)  # FetchReach 기준 obs dim = 25
    residual_policy.load_state_dict(torch.load("ppo_residual_policy.pth"))
    residual_policy.eval()

    raw_env = gym.make("FetchReach-v3", render_mode="human", max_episode_steps=300)
    wrapped_env = ResidualWrapper(raw_env, base_policy)
    env = RecordEpisodeStatistics(wrapped_env)

    for _ in range(10):
        obs, _ = env.reset()
        done = False
        while not done:
            obs_vec = process_obs(obs)
            obs_tensor = torch.tensor(obs_vec, dtype=torch.float32)
            with torch.no_grad():
                residual_action, _ = residual_policy.get_action(obs_tensor, deterministic=True)

            obs, reward, terminated, truncated, _, _ = env.env.step(residual_action.numpy())
            done = terminated or truncated

            print(reward)

if __name__ == "__main__":
    # train_residual_policy()
    visualize_combined_policy()
