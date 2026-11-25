"""OGBench-Cube and Reacher from Stable-WorldModel (swm/OGBCube-v0, swm/ReacherDMControl-v0) behind the planning
env interface, with the Stable-WorldModel / LeWM protocol: a problem is a state of a recorded episode and the state
GOAL_OFFSET steps later in the same episode, solved once the goal condition holds at any step.

A state is [qpos, qvel]. cube: the cube within 4 cm of its goal position; reacher: both joints within 0.05 rad.
The datasets were rendered on a GPU: MUJOCO_GL=egl reproduces their frames, osmesa differs slightly.
"""

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import gym
import numpy as np

from app.lala_world.data import is_val_id
from evals.lala_world.paths import SIM_RAW
from evals.simu_env_planning.envs.wrappers.pixels import PixelWrapper
from evals.simu_env_planning.envs.wrappers.tensor import TensorWrapper
from evals.simu_env_planning.envs.wrappers.time_limit import TimeLimit

GOAL_OFFSET = 25
H5 = {"cube": "cube_single_expert.h5", "reacher": "reacher.h5"}


class SwmEnv(gym.Env):
    def __init__(self):
        self.sim = self.make()
        self.sim.reset()
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=self.sim.action_space.shape, dtype=np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=self.state().shape, dtype=np.float32)

    def state(self):
        d = self.data()
        return np.concatenate([d.qpos, d.qvel])

    def info(self, success=False):
        return {"state": self.state(), "proprio": self.proprio(), "success": bool(success)}

    def seed(self, seed=None):
        pass

    def update_env(self, env_info):
        pass

    def sample_random_init_goal_states(self, seed):
        """A state of a held-out episode and the state GOAL_OFFSET steps later, read from the raw HDF5."""
        import h5py

        rng = np.random.default_rng(seed)
        with h5py.File(os.path.join(SIM_RAW, "lewm", H5[self.name]), "r") as f:
            off, n = f["ep_offset"][:], f["ep_len"][:]
            val = [i for i in range(len(n)) if is_val_id(f"{self.name}_traj/ep{i:05d}")]
            i = val[int(rng.integers(len(val)))]
            s = int(off[i]) + int(rng.integers(n[i] - GOAL_OFFSET))
            return tuple(np.concatenate([f["qpos"][t], f["qvel"][t]]) for t in (s, s + GOAL_OFFSET))

    def prepare(self, seed, init_state, env_info=None):
        self.load(np.asarray(init_state, dtype=np.float64))
        self.set_goal(None)
        return self.state(), self.info()

    def reset(self, seed=None, options=None):
        return self.prepare(seed, self.state())

    def step(self, action):
        _, reward, done, _, _ = self.sim.step(np.asarray(action, dtype=np.float64))
        return self.state(), reward, bool(done), False, self.info(done)


class Cube(SwmEnv):
    name = "cube"

    def make(self):
        from stable_worldmodel.envs.ogbench.cube_env import CubeEnv

        return CubeEnv(env_type="single", multiview=False, visualize_info=False, terminate_at_goal=True)

    def data(self):
        return self.sim._data

    def cube(self, state):
        a = self.sim._model.joint("object_joint_0").qposadr[0]
        return np.asarray(state, dtype=np.float64)[a : a + 7]

    def proprio(self):
        ob = self.sim.compute_ob_info()
        return np.concatenate([ob["proprio/effector_pos"], ob["proprio/gripper_opening"]])

    def load(self, state):
        self.sim.reset(options={"task_id": 1, "state": state})

    def set_goal(self, goal_state):
        pose = np.array([10.0, 10.0, 10.0, 1.0, 0.0, 0.0, 0.0]) if goal_state is None else self.cube(goal_state)
        self.sim.set_target_pos(0, pose[:3], pose[3:])

    def eval_state(self, goal_state, cur_state):
        d = float(np.linalg.norm(self.cube(cur_state)[:3] - self.cube(goal_state)[:3]))
        return {"success": d <= 0.04, "state_dist": d}

    def render(self, mode=None, width=224, height=224):
        return self.sim.render()


class Reacher(SwmEnv):
    name = "reacher"

    def make(self):
        from stable_worldmodel.envs.dmcontrol.reacher import ReacherDMControlWrapper

        return ReacherDMControlWrapper(task="qpos_match")

    def data(self):
        return self.sim.env.physics.data

    def proprio(self):
        return np.concatenate([self.sim.info["finger_pos"], self.data().qvel])

    def load(self, state):
        self.sim.reset(options={"state": state})

    def set_goal(self, goal_state):
        self.sim.env.task.target_qpos = None if goal_state is None else np.asarray(goal_state, dtype=np.float64)[:2]

    def eval_state(self, goal_state, cur_state):
        d = np.abs(np.asarray(cur_state)[:2] - np.asarray(goal_state)[:2])
        return {"success": bool((d < 0.05).all()), "state_dist": float(d.max())}

    def render(self, mode=None, width=224, height=224):
        return self.sim.render(width=width, height=height)


def make_env(cfg):
    gym.logger.set_level(40)
    env = {"swm-cube": Cube, "swm-reacher": Reacher}[cfg.task_specification.task]()
    env = TimeLimit(env, max_episode_steps=cfg.task_specification.max_episode_steps)
    env.max_episode_steps = env._max_episode_steps
    env = TensorWrapper(env)
    env = PixelWrapper(cfg, env)
    return env
