import gymnasium as gym
import numpy as np
import time

ENV_NAME = "MountainCar-v0"
DISCRETE_OS_SIZE = (150, 150)
GAMMA = 0.99
EVAL_THRESHOLD = 1e-3
MAX_PI_ITERATIONS = 100
MAX_POLICY_EVAL_ITER = 100

env = gym.make(ENV_NAME)
low = env.observation_space.low
high = env.observation_space.high
n_actions = env.action_space.n
discrete_window_size = (high - low) / DISCRETE_OS_SIZE

print(f"Максимальні значення (позиція, швидкість): {high}")
print(f"Мінімальні значення (позиція, швидкість): {low}")
print(f"Кількість дій: {n_actions}")


def get_discrete_state(state):
    if isinstance(state, tuple):
        state = state[0]

    discrete_state = (state - low) / discrete_window_size
    discrete_state = discrete_state.astype(int)

    return tuple(np.clip(discrete_state, [0, 0], [DISCRETE_OS_SIZE[0]-1, DISCRETE_OS_SIZE[1]-1]))



def build_transition_model(env):
    P = {}

    for pos_idx in range(DISCRETE_OS_SIZE[0]):
        for vel_idx in range(DISCRETE_OS_SIZE[1]):
            state = (pos_idx, vel_idx)
            P[state] = {}

            real_pos = low[0] + (pos_idx + 0.5) * discrete_window_size[0]
            real_vel = low[1] + (vel_idx + 0.5) * discrete_window_size[1]

            for action in range(n_actions):
                env.reset()
                env.unwrapped.state = np.array([real_pos, real_vel])
                next_state, reward, terminated, truncated, _ = env.step(action)
                P[state][action] = (get_discrete_state(next_state), reward, terminated)

    return P


def policy_evaluation(policy, P, threshold=EVAL_THRESHOLD, max_iterations=MAX_POLICY_EVAL_ITER):
    V = np.zeros(DISCRETE_OS_SIZE)

    for _ in range(max_iterations):
        delta = 0
        V_old = V.copy()

        for pos in range(DISCRETE_OS_SIZE[0]):
            for vel in range(DISCRETE_OS_SIZE[1]):
                state = (pos, vel)
                action = policy[state]
                next_state, reward, done = P[state][action]

                V[state] = reward if done else reward + GAMMA * V_old[next_state]
                delta = max(delta, abs(V[state] - V_old[state]))

        if delta < threshold:
            break

    return V


def policy_improvement(V, P):
    new_policy = np.zeros(DISCRETE_OS_SIZE, dtype=int)

    for pos in range(DISCRETE_OS_SIZE[0]):
        for vel in range(DISCRETE_OS_SIZE[1]):
            state = (pos, vel)
            q_values = []

            for action in range(n_actions):
                next_state, reward, done = P[state][action]
                q_values.append(reward if done else reward + GAMMA * V[next_state])

            new_policy[state] = np.argmax(q_values)

    return new_policy


def policy_iteration(P):
    policy = np.random.randint(0, n_actions, size=DISCRETE_OS_SIZE)
    for iteration in range(MAX_PI_ITERATIONS):
        print(f"Policy Iteration: ітерація {iteration + 1}")

        V = policy_evaluation(policy, P)

        new_policy = policy_improvement(V, P)

        if np.array_equal(policy, new_policy):
            print(f"Політика стабілізувалась на ітерації {iteration + 1}")
            break

        policy = new_policy

    return policy, V


def run_trained_agent(env_name, policy, episodes=3):
    env_vis = gym.make(env_name, render_mode="human")

    for ep in range(episodes):
        state, _ = env_vis.reset()
        done = False
        total_reward = 0

        print(f"\nЗапуск епізоду №{ep + 1}")

        while not done:
            action = policy[get_discrete_state(state)]
            state, reward, terminated, truncated, _ = env_vis.step(action)
            done = terminated or truncated
            total_reward += reward
            time.sleep(0.01)

        print(f"Епізод завершено. Нагорода: {total_reward}")

    env_vis.close()


def test_policy(env_name, policy, episodes=100):
    env_test = gym.make(env_name)
    steps_list = []
    success_count = 0

    for _ in range(episodes):
        state, _ = env_test.reset()
        done = False
        steps = 0

        while not done:
            action = policy[get_discrete_state(state)]
            state, reward, terminated, truncated, _ = env_test.step(action)
            done = terminated or truncated
            steps += 1

        steps_list.append(steps)
        if state[0] >= 0.5:
            success_count += 1

    env_test.close()
    return {
        "mean_steps": np.mean(steps_list),
        "success_rate": success_count / episodes
    }


transition_model = build_transition_model(env)
optimal_policy, V_table = policy_iteration(transition_model)

run_trained_agent(ENV_NAME, optimal_policy)
pi_stats = test_policy(ENV_NAME, optimal_policy, episodes=500)
print("\nPolicy Iteration results:", pi_stats)