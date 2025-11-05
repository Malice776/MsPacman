import tensorflow as tf
from tensorflow.keras import layers, Model, saving
import numpy as np
import gymnasium as gym
from collections import deque
import cv2
import ale_py
import os
import time
from tqdm import trange

# ---------------- ALE ----------------
gym.register_envs(ale_py)

# ---------------- Wrappers ----------------
class MaxAndSkipEnv(gym.Wrapper):
    def __init__(self, env, skip=4):
        super().__init__(env)
        self._skip = skip
        self._obs_buffer = deque(maxlen=skip)

    def step(self, action):
        total_reward = 0.0
        done = False
        info = {}
        for _ in range(self._skip):
            obs, reward, terminated, truncated, info = self.env.step(action)
            self._obs_buffer.append(obs)
            total_reward += reward
            if terminated or truncated:
                done = True
                break
        max_frame = np.max(np.stack(self._obs_buffer, axis=0), axis=0)
        return max_frame, np.sign(total_reward), done, truncated, info

    def reset(self, **kwargs):
        self._obs_buffer.clear()
        obs, info = self.env.reset(**kwargs)
        self._obs_buffer.append(obs)
        return obs, info

class ProcessFrame84(gym.ObservationWrapper):
    def __init__(self, env):
        super().__init__(env)
        self.observation_space = gym.spaces.Box(low=0, high=255, shape=(84,84,1), dtype=np.uint8)

    def observation(self, obs):
        return ProcessFrame84.process(obs)

    @staticmethod
    def process(frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        resized = cv2.resize(gray, (84,84), interpolation=cv2.INTER_AREA)
        return resized.reshape((84,84,1)).astype(np.uint8)

class FrameStack(gym.ObservationWrapper):
    def __init__(self, env, k):
        super().__init__(env)
        self.k = k
        self.frames = deque(maxlen=k)
        shp = env.observation_space.shape
        self.observation_space = gym.spaces.Box(low=0, high=255, shape=(shp[0], shp[1], shp[2]*k), dtype=np.uint8)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        for _ in range(self.k):
            self.frames.append(obs)
        return self._get_obs(), info

    def observation(self, obs):
        self.frames.append(obs)
        return self._get_obs()

    def _get_obs(self):
        return np.concatenate(list(self.frames), axis=2)

def make_env(env_name, render_mode=None):
    env = gym.make(env_name, render_mode=render_mode)
    env = MaxAndSkipEnv(env, skip=4)
    env = ProcessFrame84(env)
    env = FrameStack(env, k=4)
    return env

# ---------------- Attention Layer ----------------
class AttentionLayer(layers.Layer):
    def __init__(self, channels):
        super().__init__()
        self.query = layers.Conv2D(channels//8, 1)
        self.key = layers.Conv2D(channels//8, 1)
        self.value = layers.Conv2D(channels, 1)
        self.gamma = tf.Variable(0.0, trainable=True, dtype=tf.float32)

    def call(self, x):
        batch = tf.shape(x)[0]
        h = tf.shape(x)[1]
        w = tf.shape(x)[2]
        c = tf.shape(x)[3]
        q = tf.reshape(self.query(x), (batch, -1, c//8))
        k = tf.reshape(self.key(x), (batch, -1, c//8))
        v = tf.reshape(self.value(x), (batch, -1, c))
        attention = tf.nn.softmax(tf.matmul(q, k, transpose_b=True), axis=-1)
        out = tf.matmul(attention, v)
        out = tf.reshape(out, (batch, h, w, c))
        return self.gamma * out + x

# ---------------- Dueling DQN ----------------
@saving.register_keras_serializable()
class DuelingDQN(Model):
    def __init__(self, action_size, **kwargs):
        super().__init__(**kwargs)
        self.action_size = action_size
        self.conv1 = layers.Conv2D(32, 8, 4, activation='relu')
        self.conv2 = layers.Conv2D(64, 4, 2, activation='relu')
        self.conv3 = layers.Conv2D(64, 3, 1, activation='relu')
        self.attention = AttentionLayer(64)
        self.flatten = layers.Flatten()
        self.fc1 = layers.Dense(512, activation='relu')
        self.value = layers.Dense(1)
        self.advantage = layers.Dense(action_size)

    def call(self, x):
        x = tf.cast(x, tf.float32) / 255.0
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.attention(x)
        x = self.flatten(x)
        x = self.fc1(x)
        v = self.value(x)
        a = self.advantage(x)
        q = v + (a - tf.reduce_mean(a, axis=1, keepdims=True))
        return q

    def get_config(self):
        config = super().get_config()
        config.update({"action_size": self.action_size})
        return config

# ---------------- Replay Buffer ----------------
class ReplayBuffer:
    def __init__(self, size, state_shape):
        self.size = size
        self.ptr = 0
        self.full = False
        self.states = np.zeros((size, *state_shape), dtype=np.uint8)
        self.actions = np.zeros(size, dtype=np.int32)
        self.rewards = np.zeros(size, dtype=np.float32)
        self.next_states = np.zeros((size, *state_shape), dtype=np.uint8)
        self.dones = np.zeros(size, dtype=np.float32)

    def add(self, s, a, r, s_, d):
        self.states[self.ptr] = s
        self.actions[self.ptr] = a
        self.rewards[self.ptr] = r
        self.next_states[self.ptr] = s_
        self.dones[self.ptr] = d
        self.ptr = (self.ptr + 1) % self.size
        if self.ptr == 0:
            self.full = True

    def sample(self, batch_size):
        max_i = self.size if self.full else self.ptr
        idx = np.random.choice(max_i, batch_size, replace=False)
        return (
            np.array(self.states[idx], dtype=np.float32),
            np.array(self.actions[idx]),
            np.array(self.rewards[idx]),
            np.array(self.next_states[idx], dtype=np.float32),
            np.array(self.dones[idx])
        )

    def save_to_file(self, path):
        np.savez_compressed(
            path,
            states=self.states,
            actions=self.actions,
            rewards=self.rewards,
            next_states=self.next_states,
            dones=self.dones,
            ptr=self.ptr,
            full=self.full
        )

    def load_from_file(self, path):
        data = np.load(path, allow_pickle=False)
        self.states[:] = data['states']
        self.actions[:] = data['actions']
        self.rewards[:] = data['rewards']
        self.next_states[:] = data['next_states']
        self.dones[:] = data['dones']
        self.ptr = int(data['ptr'])
        self.full = bool(data['full'])

# ---------------- Agent ----------------
class DARQN:
    def __init__(self, state_shape, action_size, gamma=0.99, lr=0.00025):
        self.action_size = action_size
        self.gamma = gamma
        self.model = DuelingDQN(action_size)
        self.target_model = DuelingDQN(action_size)
        self.optimizer = tf.keras.optimizers.Adam(learning_rate=lr)
        dummy = tf.zeros((1, *state_shape))
        _ = self.model(dummy)
        _ = self.target_model(dummy)
        self.update_target()

    def update_target(self):
        self.target_model.set_weights(self.model.get_weights())

    def act(self, state, epsilon):
        if np.random.rand() < epsilon:
            return np.random.randint(self.action_size)
        q_values = self.model(np.expand_dims(state, axis=0))
        return int(tf.argmax(q_values[0]).numpy())

    def train(self, batch, target_update_freq, step):
        states, actions, rewards, next_states, dones = batch
        next_q_main = self.model(next_states)
        next_actions = tf.cast(tf.argmax(next_q_main, axis=1), tf.int32)
        next_q_target = self.target_model(next_states)
        indices = tf.stack([tf.range(next_q_target.shape[0], dtype=tf.int32), next_actions], axis=1)
        max_next_q = tf.gather_nd(next_q_target, indices)
        target_q = rewards + (1.0 - dones) * self.gamma * max_next_q

        with tf.GradientTape() as tape:
            q = self.model(states)
            indices = tf.stack([tf.range(q.shape[0], dtype=tf.int32), tf.cast(actions, tf.int32)], axis=1)
            q_action = tf.gather_nd(q, indices)
            loss = tf.reduce_mean(tf.square(target_q - q_action))

        grads = tape.gradient(loss, self.model.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.model.trainable_variables))

        if step % target_update_freq == 0:
            self.update_target()

# ---------------- Save / Load ----------------
def save_snapshot(save_dir, idx, agent, replay_buffer, epsilon, step):
    sub = os.path.join(save_dir, f"pacman_{idx}")
    os.makedirs(sub, exist_ok=True)

    model_path = os.path.join(sub, "model.keras")
    agent.model.save(model_path)

    ckpt = tf.train.Checkpoint(model=agent.model, target=agent.target_model, optimizer=agent.optimizer)
    ckpt_prefix = os.path.join(sub, "ckpt")
    ckpt.save(ckpt_prefix)

    np.savez(os.path.join(sub, "train_state.npz"), epsilon=float(epsilon), step=int(step))
    replay_buffer.save_to_file(os.path.join(sub, "replay.npz"))

    print(f"Snapshot sauvegardé: {sub}")

def load_snapshot(subdir, agent, replay_buffer):
    model_file = os.path.join(subdir, "model.keras")
    if os.path.exists(model_file):
        loaded = tf.keras.models.load_model(model_file, compile=False)
        agent.model.set_weights(loaded.get_weights())

    latest_ckpt = tf.train.latest_checkpoint(subdir)
    if latest_ckpt:
        ckpt = tf.train.Checkpoint(model=agent.model, target=agent.target_model, optimizer=agent.optimizer)
        ckpt.restore(latest_ckpt).expect_partial()

    replay_file = os.path.join(subdir, "replay.npz")
    if os.path.exists(replay_file):
        replay_buffer.load_from_file(replay_file)

    train_state_file = os.path.join(subdir, "train_state.npz")
    if os.path.exists(train_state_file):
        st = np.load(train_state_file)
        epsilon = float(st["epsilon"])
        step = int(st["step"])
    else:
        epsilon = 1.0
        step = 0
    return epsilon, step

# ---------------- Training ----------------
def train(agent, buffer, env, start_step=0, start_epsilon=1.0, num_steps=60000, save_interval=2000, save_dir="modelP"):
    os.makedirs(save_dir, exist_ok=True)
    epsilon = float(start_epsilon)
    eps_min = 0.01
    eps_decay = 0.999963
    batch_size = 32
    target_update_freq = 1000

    state, _ = env.reset()
    step = int(start_step)
    
    existing = sorted([d for d in os.listdir(save_dir) if d.startswith("pacman_")])
    next_idx = len(existing) + 1

    start_time = time.time()

    for step_idx in trange(step + 1, step + num_steps + 1, desc="Training"):
        step = step_idx
        action = agent.act(state, epsilon)
        next_state, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        buffer.add(state, action, reward, next_state, float(done))
        state = next_state
        if done:
            state, _ = env.reset()

        if step > 1000 and buffer.ptr > batch_size:
            batch = buffer.sample(batch_size)
            agent.train(batch, target_update_freq, step)

        epsilon = max(eps_min, epsilon * eps_decay)

        # Affichage périodique de ETA
        if step % 1000 == 0:
            elapsed = time.time() - start_time
            steps_done = step - start_step
            steps_left = num_steps - steps_done
            time_per_step = elapsed / steps_done
            eta = steps_left * time_per_step
            eta_min, eta_sec = divmod(int(eta), 60)
            print(f"Step: {step}, Epsilon: {epsilon:.4f}, ETA: {eta_min}m{eta_sec}s")

        if step % save_interval == 0:
            save_snapshot(save_dir, next_idx, agent, buffer, epsilon, step)
            next_idx += 1

    save_snapshot(save_dir, next_idx, agent, buffer, epsilon, step)
    print("Entraînement terminé.")

# ---------------- Play / Evaluate ----------------
def play(env_name, model_dir, episodes=5):
    model_file = os.path.join(model_dir, "model.keras")
    if not os.path.exists(model_file):
        raise FileNotFoundError(f"{model_file} not found.")
    env = make_env(env_name, render_mode="human")
    agent_model = tf.keras.models.load_model(model_file, compile=False)
    for ep in range(episodes):
        state, _ = env.reset()
        done = False
        total_reward = 0
        while not done:
            q_values = agent_model(np.expand_dims(state, axis=0))
            action = int(tf.argmax(q_values[0]).numpy())
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            total_reward += reward
            state = next_state
        print(f"Episode {ep+1} : score {total_reward}")
    env.close()

# ---------------- Main ----------------
if __name__ == "__main__":
    save_dir = "modelP"
    os.makedirs(save_dir, exist_ok=True)

    snapshots = sorted([d for d in os.listdir(save_dir) if os.path.isdir(os.path.join(save_dir, d)) and d.startswith("pacman_")])
    print("Snapshots disponibles :")
    if snapshots:
        for i, s in enumerate(snapshots):
            print(f"{i+1} - {s}")
    else:
        print("Aucun snapshot (pas de save) trouvé.")

    print("\nChoisis une option :")
    print("1 - Créer un nouveau modèle et entraîner")
    print("2 - Reprendre un snapshot existant (continuer entraînement)")
    print("3 - Tester un snapshot existant (play)")
    choice = input("Option (1/2/3) : ").strip()

    env_name = "ALE/MsPacman-v5"
    env = make_env(env_name, render_mode=None)
    state_shape = env.observation_space.shape
    action_size = env.action_space.n

    agent = DARQN(state_shape, action_size)
    buffer = ReplayBuffer(50000, state_shape)

    if choice == "1":
        train(agent, buffer, env, start_step=0, start_epsilon=1.0, num_steps=60000, save_interval=2000, save_dir=save_dir)
    elif choice == "2":
        if not snapshots:
            print("Aucun snapshot à charger — démarrage nouveau modèle.")
            train(agent, buffer, env, start_step=0, start_epsilon=1.0, num_steps=60000, save_interval=2000, save_dir=save_dir)
        else:
            print("Sélectionne le numéro du snapshot à charger :")
            idx = int(input(f"Numéro (1-{len(snapshots)}): ").strip()) - 1
            subdir = os.path.join(save_dir, snapshots[idx])
            epsilon, step = load_snapshot(subdir, agent, buffer)
            print(f"Snapshot chargé depuis {subdir} — epsilon={epsilon:.4f}, step={step}")
            train(agent, buffer, env, start_step=step, start_epsilon=epsilon, num_steps=60000, save_interval=2000, save_dir=save_dir)
    elif choice == "3":
        if not snapshots:
            print("Aucun snapshot pour tester !")
        else:
            print("Sélectionne le numéro du snapshot à tester :")
            idx = int(input(f"Numéro (1-{len(snapshots)}): ").strip()) - 1
            subdir = os.path.join(save_dir, snapshots[idx])
            print(f"Testing snapshot: {subdir}")
            play(env_name, subdir, episodes=5)
    else:
        print("Option invalide. Bye !!!!")
