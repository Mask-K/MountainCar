import gymnasium as gym
import numpy as np
import time

# ==============================
# ПАРАМЕТРИ
# ==============================

ENV_NAME = "MountainCar-v0"
DISCRETE_OS_SIZE = (150, 150)
GAMMA = 0.99
THRESHOLD = 1e-6

env = gym.make(ENV_NAME)

low = env.observation_space.low
high = env.observation_space.high
n_actions = env.action_space.n

discrete_window_size = (high - low) / DISCRETE_OS_SIZE


# ==============================
# ДИСКРЕТИЗАЦІЯ
# ==============================

def get_discrete_state(state):
    state = state[0] if isinstance(state, tuple) else state

    discrete_state = (state - low) / discrete_window_size
    discrete_state = discrete_state.astype(int)

    return tuple(
        np.clip(discrete_state, [0, 0],
                [DISCRETE_OS_SIZE[0]-1, DISCRETE_OS_SIZE[1]-1])
    )


# ==============================
# ПОБУДОВА МОДЕЛІ ПЕРЕХОДІВ
# ==============================

def build_transition_model(env):
    P = {}

    for pos in range(DISCRETE_OS_SIZE[0]):
        for vel in range(DISCRETE_OS_SIZE[1]):

            state = (pos, vel)
            P[state] = {}

            real_pos = low[0] + (pos + 0.5) * discrete_window_size[0]
            real_vel = low[1] + (vel + 0.5) * discrete_window_size[1]

            for action in range(n_actions):

                env.reset()
                env.unwrapped.state = np.array([real_pos, real_vel])

                next_state, reward, terminated, truncated, _ = env.step(action)

                P[state][action] = (
                    get_discrete_state(next_state),
                    reward,
                    terminated
                )

    return P


# ==============================
# VALUE ITERATION
# ==============================

def value_iteration(P):
    V = np.zeros(DISCRETE_OS_SIZE)

    for iteration in range(10000):
        delta = 0
        V_old = V.copy()

        for pos in range(DISCRETE_OS_SIZE[0]):
            for vel in range(DISCRETE_OS_SIZE[1]):

                state = (pos, vel)
                q_values = []

                for action in range(n_actions):
                    next_state, reward, is_goal = P[state][action]

                    if is_goal:
                        value = reward
                    else:
                        value = reward + GAMMA * V_old[next_state]

                    q_values.append(value)

                V[state] = max(q_values)
                delta = max(delta, abs(V_old[state] - V[state]))

        if delta < THRESHOLD:
            print(f"Value Iteration збігся на ітерації {iteration}")
            break

    return V


# ==============================
# ПОБУДОВА ПОЛІТИКИ
# ==============================

def extract_policy(V, P):
    policy = np.zeros(DISCRETE_OS_SIZE, dtype=int)

    for pos in range(DISCRETE_OS_SIZE[0]):
        for vel in range(DISCRETE_OS_SIZE[1]):

            state = (pos, vel)
            q_values = []

            for action in range(n_actions):
                next_state, reward, _ = P[state][action]
                q_values.append(reward + GAMMA * V[next_state])

            policy[state] = np.argmax(q_values)

    return policy


# ==============================
# ТЕСТУВАННЯ
# ==============================

def evaluate_policy(policy, episodes=200):
    env_test = gym.make(ENV_NAME)

    success = 0
    steps_list = []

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
            success += 1

    env_test.close()

    return {
        "mean_steps": np.mean(steps_list),
        "success_rate": success / episodes
    }


# ==============================
# ВІЗУАЛІЗАЦІЯ
# ==============================

def run_visual(policy, episodes=3):
    env_vis = gym.make(ENV_NAME, render_mode="human")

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


# ==============================
# MAIN
# ==============================

transition_model = build_transition_model(env)
V_table = value_iteration(transition_model)
optimal_policy = extract_policy(V_table, transition_model)

stats = evaluate_policy(optimal_policy, episodes=500)
print("Value Iteration results:", stats)

run_visual(optimal_policy)