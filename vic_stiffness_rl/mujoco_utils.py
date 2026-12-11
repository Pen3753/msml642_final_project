from __future__ import annotations

from collections.abc import Iterable, Sequence

import mujoco
import mujoco_menagerie as mm
import numpy as np

PANDA_ARM_JOINTS: tuple[str, ...] = (
    "joint1",
    "joint2",
    "joint3",
    "joint4",
    "joint5",
    "joint6",
    "joint7",
)

PANDA_HOME_QPOS = np.array(
    [0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853], dtype=np.float64
)


def load_panda_torque_spec(
    sim_dt: float,
    torque_limits: Sequence[float],
) -> mujoco.MjSpec:
    robot = mm.get("franka_emika_panda")
    spec: mujoco.MjSpec | None = None
    for variant in ("panda_nohand", "panda_nohand.xml", "panda"):
        try:
            spec = robot.spec(variant)
            break
        except Exception:
            continue
    if spec is None:
        raise RuntimeError(
            "Could not load Franka Emika Panda spec from mujoco_menagerie."
        )
    spec = spec.copy()

    hand_body = spec.body("hand")
    if hand_body is not None:
        spec.delete(hand_body)
    for eq in list(spec.equalities):
        spec.delete(eq)
    for td in list(spec.tendons):
        spec.delete(td)

    for act in list(spec.actuators):
        spec.delete(act)

    for jname, limit in zip(PANDA_ARM_JOINTS, torque_limits):
        act = spec.add_actuator(
            name=f"torque_{jname}",
            target=jname,
            trntype=mujoco.mjtTrn.mjTRN_JOINT,
            ctrllimited=True,
            ctrlrange=[-float(limit), float(limit)],
        )
        act.gaintype = mujoco.mjtGain.mjGAIN_FIXED
        act.biastype = mujoco.mjtBias.mjBIAS_NONE
        act.dyntype = mujoco.mjtDyn.mjDYN_NONE
        act.gainprm[0] = 1.0

    spec.option.timestep = sim_dt
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC

    spec.worldbody.add_light(
        name="overhead_light",
        pos=[0.3, 0.0, 2.0],
        dir=[0.0, 0.0, -1.0],
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
    )
    spec.worldbody.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[2.0, 2.0, 0.1],
        rgba=[0.92, 0.92, 0.94, 1.0],
    )
    spec.worldbody.add_camera(
        name="eval_cam",
        pos=[1.25, -0.95, 0.85],
        xyaxes=[0.6, 0.8, 0.0, -0.35, 0.26, 0.90],
        fovy=45.0,
    )
    return spec


def attach_rigid_tool(
    spec: mujoco.MjSpec,
    tool_length: float,
    tool_radius: float,
    tip_spherical: bool = True,
    rgba: Sequence[float] = (0.2, 0.25, 0.3, 1.0),
) -> list[str]:
    link7 = spec.body("link7")
    if link7 is None:
        raise RuntimeError("Expected 'link7' body in Panda MjSpec.")

    tool_body = link7.add_body(
        name="ee_tool",
        pos=[0.0, 0.0, 0.107],
        ipos=[0.0, 0.0, 0.5 * tool_length],
        mass=0.25,
        inertia=[1e-4, 1e-4, 5e-5],
        explicitinertial=True,
    )

    tool_body.add_geom(
        name="ee_collar",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0.0, 0.0, 0.01],
        size=[0.028, 0.01, 0.0],
        rgba=[0.12, 0.12, 0.14, 1.0],
        contype=0,
        conaffinity=0,
    )

    shaft_len = max(tool_length - (tool_radius if tip_spherical else 0.0), 0.01)
    tool_body.add_geom(
        name="ee_shaft",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0.0, 0.0, 0.5 * shaft_len],
        size=[tool_radius, 0.5 * shaft_len, 0.0],
        rgba=list(rgba),
        friction=[0.1, 0.005, 0.0001],
        solref=[0.005, 1.0],
        solimp=[0.95, 0.99, 0.001, 0.5, 2.0],
    )
    geom_names = ["ee_shaft"]

    if tip_spherical:
        tool_body.add_geom(
            name="ee_tip_geom",
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            pos=[0.0, 0.0, shaft_len],
            size=[tool_radius, 0.0, 0.0],
            rgba=[0.85, 0.25, 0.2, 1.0],
            friction=[0.1, 0.005, 0.0001],
            solref=[0.005, 1.0],
            solimp=[0.95, 0.99, 0.001, 0.5, 2.0],
        )
        geom_names.append("ee_tip_geom")

    tool_body.add_site(
        name="ee_tip",
        pos=[0.0, 0.0, tool_length],
        size=[0.005, 0.005, 0.005],
        rgba=[1.0, 0.2, 0.2, 1.0],
    )
    return geom_names


_FT_BUF = np.zeros(6, dtype=np.float64)


def compute_ee_contact_force(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    tool_geom_ids: set[int],
) -> np.ndarray:
    total_force = np.zeros(3, dtype=np.float64)
    ncon = data.ncon
    if ncon == 0:
        return total_force

    geoms = data.contact.geom
    frames = data.contact.frame
    for i in range(ncon):
        g1 = int(geoms[i, 0])
        g2 = int(geoms[i, 1])
        in_g1 = g1 in tool_geom_ids
        in_g2 = g2 in tool_geom_ids
        if not (in_g1 or in_g2) or (in_g1 and in_g2):
            continue

        mujoco.mj_contactForce(model, data, i, _FT_BUF)
        f_world_on_g2 = frames[i].reshape(3, 3).T @ _FT_BUF[:3]
        if in_g2:
            total_force += f_world_on_g2
        else:
            total_force -= f_world_on_g2
    return total_force


def solve_arm_ik(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    ee_site_id: int,
    arm_qpos_ids: Sequence[int],
    arm_dof_ids: Sequence[int],
    target_pos: np.ndarray,
    target_rot: np.ndarray | None = None,
    q_init: np.ndarray = PANDA_HOME_QPOS,
    max_iters: int = 120,
    tol: float = 1e-4,
) -> np.ndarray:
    data.qpos[arm_qpos_ids] = q_init.copy()
    data.qvel[arm_dof_ids] = 0.0

    jacp = np.zeros((3, model.nv), dtype=np.float64)
    jacr = np.zeros((3, model.nv), dtype=np.float64)
    jnt_low = model.jnt_range[arm_qpos_ids, 0]
    jnt_high = model.jnt_range[arm_qpos_ids, 1]

    for _ in range(max_iters):
        mujoco.mj_fwdPosition(model, data)
        pos_err = target_pos - data.site_xpos[ee_site_id]

        if target_rot is not None:
            curr_rot = data.site_xmat[ee_site_id].reshape(3, 3)
            M = target_rot @ curr_rot.T
            r_err = 0.5 * np.array(
                [M[2, 1] - M[1, 2], M[0, 2] - M[2, 0], M[1, 0] - M[0, 1]],
                dtype=np.float64,
            )
            err = np.concatenate([pos_err, 0.5 * r_err])
            if np.linalg.norm(pos_err) < tol and np.linalg.norm(r_err) < 1e-3:
                break
        else:
            err = pos_err
            if np.linalg.norm(pos_err) < tol:
                break

        mujoco.mj_jacSite(model, data, jacp, jacr, ee_site_id)
        Jp = jacp[:, arm_dof_ids]
        if target_rot is not None:
            Jr = jacr[:, arm_dof_ids]
            J = np.vstack([Jp, Jr])
        else:
            J = Jp

        lam = 1e-2
        dq = J.T @ np.linalg.solve(J @ J.T + (lam**2) * np.eye(J.shape[0]), err)
        q_next = np.clip(data.qpos[arm_qpos_ids] + 0.6 * dq, jnt_low, jnt_high)
        data.qpos[arm_qpos_ids] = q_next

    mujoco.mj_forward(model, data)
    return data.qpos[arm_qpos_ids].copy()


def resolve_ids(
    model: mujoco.MjModel, names: Iterable[str], obj_type: mujoco.mjtObj
) -> list[int]:
    ids = []
    for name in names:
        idx = mujoco.mj_name2id(model, obj_type, name)
        if idx < 0:
            raise KeyError(f"MuJoCo object '{name}' ({obj_type}) not found in model.")
        ids.append(int(idx))
    return ids
