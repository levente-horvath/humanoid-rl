"""Loading and indexing for the Unitree G1 MuJoCo model."""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np


MODEL_RELATIVE_PATH = Path("models") / "unitree_g1" / "scene.xml"

FETCH_HINT = (
    "Unitree G1 assets are not committed to this repository. Run "
    "./scripts/fetch_unitree_model.sh unitree_g1 to download them from "
    "MuJoCo Menagerie."
)

# The twelve leg joints, in the order the policy sees and drives them.
LEG_JOINTS = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
)

# A crouched stance. Straight legs cannot absorb landing, and a deep crouch
# costs knee torque, so this sits near the shallow end of a usable range.
STANCE_POSE = np.array(
    [-0.20, 0.0, 0.0, 0.42, -0.23, 0.0, -0.20, 0.0, 0.0, 0.42, -0.23, 0.0],
    dtype=np.float64,
)

# Everything above the pelvis is held here. Walking is a leg problem first;
# these are the joints the policy does not drive.
HELD_POSE = {
    "waist_yaw_joint": 0.0,
    "waist_roll_joint": 0.0,
    "waist_pitch_joint": 0.0,
    "left_shoulder_pitch_joint": 0.25,
    "left_shoulder_roll_joint": 0.22,
    "left_shoulder_yaw_joint": 0.0,
    "left_elbow_joint": 1.0,
    "left_wrist_roll_joint": 0.0,
    "left_wrist_pitch_joint": 0.0,
    "left_wrist_yaw_joint": 0.0,
    "right_shoulder_pitch_joint": 0.25,
    "right_shoulder_roll_joint": -0.22,
    "right_shoulder_yaw_joint": 0.0,
    "right_elbow_joint": 1.0,
    "right_wrist_roll_joint": 0.0,
    "right_wrist_pitch_joint": 0.0,
    "right_wrist_yaw_joint": 0.0,
}

FOOT_BODIES = ("left_ankle_roll_link", "right_ankle_roll_link")
BASE_BODY = "pelvis"
FLOOR_GEOM = "floor"


def resolve_model_path() -> Path:
    return Path(__file__).resolve().parent.parent / MODEL_RELATIVE_PATH


def _require(model: mujoco.MjModel, obj: int, name: str, kind: str) -> int:
    identifier = mujoco.mj_name2id(model, obj, name)
    if identifier < 0:
        raise ValueError(f"G1 model has no {kind} named '{name}'")
    return identifier


class G1Model:
    """Index bookkeeping for the G1: leg joints, feet, base, and stance pose."""

    def __init__(self) -> None:
        path = resolve_model_path()
        if not path.exists():
            raise FileNotFoundError(f"G1 model not found: {path}\n{FETCH_HINT}")
        self.mj_model = mujoco.MjModel.from_xml_path(str(path))
        model = self.mj_model

        self.leg_qpos_indices = np.empty(len(LEG_JOINTS), dtype=np.intp)
        self.leg_qvel_indices = np.empty(len(LEG_JOINTS), dtype=np.intp)
        self.leg_actuator_indices = np.empty(len(LEG_JOINTS), dtype=np.intp)
        for slot, joint_name in enumerate(LEG_JOINTS):
            joint_id = _require(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name, "joint")
            self.leg_qpos_indices[slot] = model.jnt_qposadr[joint_id]
            self.leg_qvel_indices[slot] = model.jnt_dofadr[joint_id]
            self.leg_actuator_indices[slot] = self._actuator_for(joint_id, joint_name)

        self.joint_limits_low = np.empty(len(LEG_JOINTS), dtype=np.float64)
        self.joint_limits_high = np.empty(len(LEG_JOINTS), dtype=np.float64)
        for slot, joint_name in enumerate(LEG_JOINTS):
            joint_id = _require(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name, "joint")
            self.joint_limits_low[slot] = model.jnt_range[joint_id][0]
            self.joint_limits_high[slot] = model.jnt_range[joint_id][1]

        self.base_body_id = _require(model, mujoco.mjtObj.mjOBJ_BODY, BASE_BODY, "body")
        self.floor_geom_id = _require(model, mujoco.mjtObj.mjOBJ_GEOM, FLOOR_GEOM, "geom")
        self.foot_body_ids = tuple(
            _require(model, mujoco.mjtObj.mjOBJ_BODY, name, "body") for name in FOOT_BODIES
        )
        self.foot_geom_ids = tuple(
            frozenset(
                geom
                for geom in range(model.ngeom)
                if model.geom_bodyid[geom] == body_id and model.geom_contype[geom] != 0
            )
            for body_id in self.foot_body_ids
        )

        self.default_qpos = self._build_default_qpos()
        self.default_ctrl = self._build_default_ctrl()
        self.stance_height = self._measure_stance_height()

    def _actuator_for(self, joint_id: int, joint_name: str) -> int:
        model = self.mj_model
        matches = [
            actuator
            for actuator in range(model.nu)
            if model.actuator_trnid[actuator, 0] == joint_id
        ]
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one actuator for '{joint_name}'")
        return matches[0]

    def _build_default_qpos(self) -> np.ndarray:
        model = self.mj_model
        qpos = np.zeros(model.nq, dtype=np.float64)
        qpos[3] = 1.0
        qpos[self.leg_qpos_indices] = STANCE_POSE
        for joint_name, value in HELD_POSE.items():
            joint_id = _require(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name, "joint")
            qpos[model.jnt_qposadr[joint_id]] = value
        return qpos

    def _build_default_ctrl(self) -> np.ndarray:
        model = self.mj_model
        ctrl = np.zeros(model.nu, dtype=np.float64)
        for actuator in range(model.nu):
            joint_id = int(model.actuator_trnid[actuator, 0])
            if joint_id >= 0:
                ctrl[actuator] = self.default_qpos[model.jnt_qposadr[joint_id]]
        return ctrl

    def _measure_stance_height(self) -> float:
        """Pelvis height that puts the stance pose's lowest contact on the floor."""
        model = self.mj_model
        data = mujoco.MjData(model)
        data.qpos[:] = self.default_qpos
        data.qpos[2] = 1.0
        mujoco.mj_forward(model, data)
        lowest = min(
            float(data.geom_xpos[geom][2] - model.geom_size[geom][0])
            for geom in range(model.ngeom)
            if model.geom_contype[geom] != 0
            and model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_PLANE
        )
        return 1.0 - lowest

    def foot_contacts(self, data: mujoco.MjData) -> np.ndarray:
        contacts = np.zeros(2, dtype=np.float64)
        for index in range(data.ncon):
            contact = data.contact[index]
            pair = {int(contact.geom1), int(contact.geom2)}
            if self.floor_geom_id not in pair:
                continue
            for side, geoms in enumerate(self.foot_geom_ids):
                if pair & geoms:
                    contacts[side] = 1.0
        return contacts
