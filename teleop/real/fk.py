"""MuJoCo forward-kinematics helpers shared by real control entry points."""

import mujoco
import numpy as np


RZ_PI = np.diag([-1.0, -1.0, 1.0])


class MujocoTcpPositionChecker:
    """Evaluate the gripper TCP position in the real UR5e base convention."""

    def __init__(self, model, joint_qpos_ids, base_body="base", tcp_site="gripper_pinch"):
        self._model = model
        self._data = mujoco.MjData(model)
        self._joint_qpos_ids = list(joint_qpos_ids)
        self._base_id = model.body(base_body).id
        self._tcp_site_id = model.site(tcp_site).id

    def __call__(self, q):
        """Return TCP position in metres without changing the rendered MjData."""
        self._data.qpos[self._joint_qpos_ids] = np.asarray(q, dtype=np.float64)
        mujoco.mj_kinematics(self._model, self._data)
        tcp_world = self._data.site_xpos[self._tcp_site_id]
        base_pos = self._data.xpos[self._base_id]
        base_rot = self._data.xmat[self._base_id].reshape(3, 3)
        return ((base_rot @ RZ_PI).T @ (tcp_world - base_pos)).copy()


class MujocoTcpHeightChecker:
    """Evaluate the gripper TCP height in the real UR5e base convention."""

    def __init__(self, model, joint_qpos_ids, base_body="base", tcp_site="gripper_pinch"):
        self._position = MujocoTcpPositionChecker(
            model, joint_qpos_ids, base_body, tcp_site
        )

    def __call__(self, q):
        """Return TCP height in metres without changing the rendered MjData."""
        return float(self._position(q)[2])
