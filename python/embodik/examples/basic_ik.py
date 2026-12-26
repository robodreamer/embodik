"""Basic IK example for embodiK.

Runs a short headless IK loop with the convenience API. For the interactive
Viser demo, use ``examples/01_basic_ik_simple.py``.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

import embodik

_TWO_LINK_URDF = """<?xml version="1.0"?>
<robot name="two_link">
  <link name="base_link">
    <inertial>
      <mass value="1.0"/>
      <origin xyz="0 0 0"/>
      <inertia ixx="1" ixy="0" ixz="0" iyy="1" iyz="0" izz="1"/>
    </inertial>
  </link>
  <link name="link1">
    <inertial>
      <mass value="0.5"/>
      <origin xyz="0 0 0.05"/>
      <inertia ixx="0.1" ixy="0" ixz="0" iyy="0.1" iyz="0" izz="0.1"/>
    </inertial>
  </link>
  <joint name="joint1" type="revolute">
    <parent link="base_link"/>
    <child link="link1"/>
    <origin xyz="0 0 0.1"/>
    <axis xyz="0 0 1"/>
    <limit lower="-3.14" upper="3.14" effort="100" velocity="100"/>
  </joint>
  <link name="end_effector">
    <inertial>
      <mass value="0.2"/>
      <origin xyz="0 0 0"/>
      <inertia ixx="0.05" ixy="0" ixz="0" iyy="0.05" iyz="0" izz="0.05"/>
    </inertial>
  </link>
  <joint name="joint2" type="revolute">
    <parent link="link1"/>
    <child link="end_effector"/>
    <origin xyz="0.2 0 0"/>
    <axis xyz="0 1 0"/>
    <limit lower="-3.14" upper="3.14" effort="100" velocity="100"/>
  </joint>
</robot>
"""


def _write_demo_urdf() -> Path:
    handle = tempfile.NamedTemporaryFile(mode="w", suffix=".urdf", delete=False)
    handle.write(_TWO_LINK_URDF)
    handle.close()
    return Path(handle.name)


def basic_ik_example():
    """Run a basic IK example."""
    print("=" * 60)
    print("embodiK Basic IK Example")
    print("=" * 60)

    urdf_path = _write_demo_urdf()
    try:
        robot = embodik.load_robot(urdf_path)
        q = np.array([0.0, -0.6], dtype=float)
        q_goal = np.array([0.2, -0.4], dtype=float)
        robot.update_configuration(q_goal)
        target = embodik.pose(robot.get_frame_pose("end_effector"))
        robot.update_configuration(q)

        ik = (
            embodik.IK(robot, dt=0.05)
            .frame("ee", "end_effector", position_gain=20.0, orientation_gain=10.0)
            .posture(q_ref=q_goal)
        )

        result = None
        for _ in range(80):
            result = ik.step(q, {"ee": target, "posture": q_goal})
            q = result.q
            robot.update_configuration(q)
            error = np.linalg.norm(robot.get_frame_pose("end_effector").translation - target[:3, 3])
            if error < 1e-3:
                break

        reached = robot.get_frame_pose("end_effector").translation
        print(f"\nFinal status: {None if result is None else result.status}")
        print(f"Accepted: {None if result is None else result.accepted}")
        print(f"End-effector position: {np.array2string(np.asarray(reached), precision=4)}")
        print(f"Configuration: {np.array2string(q, precision=4)}")
        print("\nFor the interactive Viser demo, run:")
        print("  python examples/01_basic_ik_simple.py")
        print("=" * 60)
    finally:
        urdf_path.unlink(missing_ok=True)


if __name__ == "__main__":
    basic_ik_example()
