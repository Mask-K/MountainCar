import gymnasium as gym
import numpy as np
from collections import defaultdict
import random
import tqdm
import time

env = gym.make("MountainCar-v0")

DISCRETE_OS_SIZE = (20, 20)
gamma = 0.99

obs_low = env.observation_space.low
obs_high = env.observation_space.high
discrete_os_win_size = (obs_high - obs_low) / DISCRETE_OS_SIZE

GOAL_POSITION = env.unwrapped.goal_position


def get_discrete_state(state):
    discrete_state = (state - obs_low) / discrete_os_win_size
    discrete_state = np.clip(discrete_state.astype(int), 0, np.array(DISCRETE_OS_SIZE) - 1)
    return tuple(discrete_state)


def epsilon_greedy_policy(state, Q, epsilon):
    if random.uniform(0, 1) < epsilon:
        return env.action_space.sample()
    else:
        return max(range(env.action_space.n), key=lambda x: Q[(state, x)])


def generate_episode(Q, epsilon):
    episode = []
    state, _ = env.reset()
    state_discrete = get_discrete_state(state)
    done = False

    while not done:
        action = epsilon_greedy_policy(state_discrete, Q, epsilon)
        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

        x = state[0]
        next_x = next_state[0]
        velocity = next_state[1]

        potential_bonus = 3 * abs(next_x + 0.5)
        kinetic_bonus   = 3 * (velocity ** 2)
        progress_bonus  = 3 * (next_x - x)
        shaped_reward   = reward + potential_bonus + kinetic_bonus + progress_bonus

        next_state_discrete = get_discrete_state(next_state)
        episode.append((state_discrete, action, shaped_reward))

        state = next_state
        state_discrete = next_state_discrete

    return episode


def generate_policy(Q):
    policy = {}
    states = {state for (state, action) in Q.keys()}
    for state in states:
        policy[state] = max(range(env.action_space.n), key=lambda x: Q[(state, x)])
    return policy


Q = defaultdict(float)
total_return = defaultdict(float)
N = defaultdict(int)

num_iterations = 10_000

print("Навчання Monte Carlo...")
for i in tqdm.tqdm(range(num_iterations)):
    epsilon = max(0.01, 1 - i / num_iterations)

    episode = generate_episode(Q, epsilon)

    all_state_action_pairs = [(s, a) for (s, a, r) in episode]
    rewards = [r for (s, a, r) in episode]

    for t, (state, action, reward) in enumerate(episode):
        if (state, action) not in all_state_action_pairs[:t]:
            G = sum((gamma ** (k - t)) * rewards[k] for k in range(t, len(rewards)))
            total_return[(state, action)] += G
            N[(state, action)] += 1
            Q[(state, action)] = total_return[(state, action)] / N[(state, action)]

policy = generate_policy(Q)


def test_policy_finally(env_name, policy, episodes=100):
    test_env = gym.make(env_name)

    steps_list   = []
    rewards_list = []
    success_count = 0

    for _ in range(episodes):
        state, _ = test_env.reset()
        done = False
        steps = 0
        total_reward = 0
        reached_goal = False

        while not done:
            discrete_state = get_discrete_state(state)
            action = policy.get(discrete_state, 0)

            state, reward, terminated, truncated, _ = test_env.step(action)
            done = terminated or truncated
            total_reward += reward
            steps += 1

            if terminated:
                reached_goal = True

        steps_list.append(steps)
        rewards_list.append(total_reward)
        if reached_goal:
            success_count += 1

    test_env.close()

    return {
        "mean_steps":   np.mean(steps_list),
        "min_steps":    np.min(steps_list),
        "max_steps":    np.max(steps_list),
        "std_steps":    np.std(steps_list),
        "mean_reward":  np.mean(rewards_list),
        "success_rate": success_count / episodes,
    }


mc_stats = test_policy_finally("MountainCar-v0", policy, episodes=200)
print("\nMonte Carlo результати:")
for k, v in mc_stats.items():
    print(f"  {k}: {v:.3f}")


def run_trained_agent(policy, episodes=3):
    env_vis = gym.make("MountainCar-v0", render_mode="human")

    for ep in range(episodes):
        state, _ = env_vis.reset()
        done = False
        total_reward = 0
        print(f"\nЕпізод {ep + 1}")

        while not done:
            discrete_state = get_discrete_state(state)
            action = policy.get(discrete_state, 0)
            state, reward, terminated, truncated, _ = env_vis.step(action)
            done = terminated or truncated
            total_reward += reward
            time.sleep(0.01)

        print(f"  Нагорода: {total_reward:.0f}")
        time.sleep(0.5)

    env_vis.close()


run_trained_agent(policy)
env.close()