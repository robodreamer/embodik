"""Plain SCALE callers with ``stall_recovery``: the stall handler keeps the user's nominal margin.

``solve_position_step`` used to re-register the live collision margin as the handler's nominal
margin on every call. Once the handler had relaxed the margin, the relaxed value became the new
nominal: the relaxation was permanent and ``stall_handler_is_relaxed()`` read False.
"""

from __future__ import annotations

import textwrap

import numpy as np

import embodik as eik

_NOMINAL = 0.02


def _trapped_slider(tmp_path):
    """A sphere on an x slider between two walls that are closer than twice the margin."""
    urdf = textwrap.dedent("""
        <robot name="trapped_slider">
          <link name="base"/>
          <link name="wall_a"><collision><geometry><box size="0.02 0.4 0.4"/></geometry></collision></link>
          <joint name="wall_a_mount" type="fixed">
            <parent link="base"/><child link="wall_a"/><origin xyz="0.505 0 0"/>
          </joint>
          <link name="wall_b"><collision><geometry><box size="0.02 0.4 0.4"/></geometry></collision></link>
          <joint name="wall_b_mount" type="fixed">
            <parent link="base"/><child link="wall_b"/><origin xyz="0.395 0 0"/>
          </joint>
          <link name="tool"><collision><geometry><sphere radius="0.03"/></geometry></collision></link>
          <joint name="slide_x" type="prismatic">
            <parent link="base"/><child link="tool"/><axis xyz="1 0 0"/>
            <limit lower="-0.5" upper="1.5" effort="10" velocity="2"/>
          </joint>
        </robot>
        """).strip()
    path = tmp_path / "trapped_slider.urdf"
    path.write_text(urdf)
    robot = eik.RobotModel(str(path), floating_base=False)
    q = np.array([0.45])  # 15 mm from both walls: inside the 20 mm margin on both sides
    robot.update_configuration(q)
    solver = eik.KinematicsSolver(robot)
    solver.dt = 0.02
    solver.enable_position_limits(True)
    solver.enable_velocity_limits(True)
    solver.add_frame_task("tool", "tool", eik.TaskType.FRAME_POSITION)
    solver.configure_collision_constraint(
        min_distance=_NOMINAL, include_pairs=list(robot.get_collision_pair_names())
    )
    solver.configure_stall_handler(stall_threshold=2)
    options = eik.PositionStepOptions()
    options.max_steps = 1
    options.dt = 0.02
    options.position_gain = 10.0
    options.orientation_gain = 0.0
    options.primary_solve_mode = eik.TaskSolveMode.SCALE
    options.stall_recovery = True
    return solver, q, options


def test_scale_stall_recovery_reports_relaxation_and_keeps_the_true_nominal(tmp_path):
    solver, q, options = _trapped_slider(tmp_path)
    relaxed_ticks = 0
    # Push into wall A, then pull back toward wall B: both are inside the margin.
    for k in range(260):
        goal = np.eye(4)
        goal[0, 3] = 0.8 if k < 200 else 0.1
        q = np.asarray(solver.solve_position_step(q, goal, "tool", options).q_solution, dtype=float)
        live = solver.stall_handler_current_min_distance()
        relaxed = solver.stall_handler_is_relaxed()
        # The flag must describe the live margin against the user's nominal, every tick.
        assert relaxed == (live < _NOMINAL - 1e-8)
        relaxed_ticks += int(relaxed)
    assert relaxed_ticks > 0, "the trapped slider should make the handler relax the margin"
    assert solver.get_collision_min_distance() < _NOMINAL
    # Disabling the handler restores its nominal margin: the user's 20 mm, not a relaxed value
    # that an earlier call re-registered as nominal.
    solver.disable_stall_handler()
    assert abs(solver.get_collision_min_distance() - _NOMINAL) < 1e-12
    assert not solver.stall_handler_is_relaxed()
