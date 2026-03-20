import numpy as np

try:
    import robosuite as suite
    HAS_ROBOSUITE = True
except ImportError:
    HAS_ROBOSUITE = False

from robosuite.utils.transform_utils import quat2axisangle


class RobosuiteVLAEnv:
    INSTRUCTIONS = {
        "Lift": "请抬起桌面上的方块",
        "PickPlaceCan": "请将易拉罐放到指定位置",
        "NutAssemblySquare": "请将方形螺母安装到螺柱上",
        "Door": "请打开门",
        "Stack": "请将红色方块叠放到绿色方块上",
    }

    def __init__(self, task="Lift", robot="Panda", image_size=224,
                 horizon=200, control_freq=20, camera="agentview",
                 has_renderer=False):
        if not HAS_ROBOSUITE:
            raise ImportError("robosuite is required: pip install robosuite")

        try:
            from robosuite import load_composite_controller_config
            controller_config = load_composite_controller_config(controller="BASIC")
        except ImportError:
            from robosuite.controllers import load_controller_config
            controller_config = load_controller_config(default_controller="OSC_POSE")
        self.env = suite.make(
            task, robots=robot, controller_configs=controller_config,
            has_renderer=has_renderer, has_offscreen_renderer=True,
            use_camera_obs=True, camera_names=camera,
            camera_heights=image_size, camera_widths=image_size,
            horizon=horizon, control_freq=control_freq, reward_shaping=True,
        )
        self.camera = camera
        self.instruction = self.INSTRUCTIONS.get(task, f"请完成{task}任务")
        self.task = task
        self._last_raw_obs = None

    @property
    def action_dim(self):
        return self.env.action_spec[0].shape[0]

    def _extract_obs(self, raw):
        self._last_raw_obs = raw
        image = raw[f"{self.camera}_image"][::-1]
        ee_pos = raw["robot0_eef_pos"].astype(np.float32)
        ee_ori = quat2axisangle(raw["robot0_eef_quat"]).astype(np.float32)
        gripper = raw["robot0_gripper_qpos"].astype(np.float32)[:1]
        proprio = np.concatenate([ee_pos, ee_ori, gripper])
        return {"image": image, "proprio": proprio, "instruction": self.instruction}

    def reset(self):
        return self._extract_obs(self.env.reset())

    def step(self, action):
        raw, reward, done, info = self.env.step(action)
        obs = self._extract_obs(raw)
        info["success"] = self.env._check_success()
        return obs, reward, done, info

    def get_cube_pos(self):
        if self._last_raw_obs is not None and "cube_pos" in self._last_raw_obs:
            return self._last_raw_obs["cube_pos"].astype(np.float32).copy()
        return None

    def render(self):
        self.env.render()

    def close(self):
        self.env.close()
