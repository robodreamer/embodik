# Convenience API

`embodik.easy` is an additive Python layer over `RobotModel` and
`KinematicsSolver`. It does not change existing solver classes, signatures, or
defaults.

`IK(..., backend="cpu"|"gpu")` defaults to CPU. `backend="gpu"` uses the same
fluent `.step()` / dict-target API and fails closed when CUDA or GPU WBC
support is missing.

::: embodik.easy
    options:
      show_root_heading: true
      show_root_toc_entry: true
      members:
        - load_robot
        - home_configuration
        - pose
        - pack_task_targets
        - IK
        - StepResult
