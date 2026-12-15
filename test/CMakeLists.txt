# Unit tests for embodik
enable_testing()

# Find GTest
find_package(GTest REQUIRED)

add_executable(test_collision_distance_query test_collision_distance_query.cpp)
target_include_directories(test_collision_distance_query PRIVATE ${CMAKE_SOURCE_DIR}/cpp_core/src)
target_link_libraries(test_collision_distance_query pinocchio::pinocchio GTest::gtest_main GTest::gtest)
add_test(NAME test_collision_distance_query COMMAND test_collision_distance_query)

add_executable(test_collision_acceleration_braking test_collision_acceleration_braking.cpp)
target_include_directories(test_collision_acceleration_braking PRIVATE ${CMAKE_SOURCE_DIR}/cpp_core/src)
target_link_libraries(test_collision_acceleration_braking GTest::gtest_main GTest::gtest)
add_test(NAME test_collision_acceleration_braking COMMAND test_collision_acceleration_braking)

add_executable(test_optimization_scaling test_optimization_scaling.cpp)
target_link_libraries(test_optimization_scaling embodik_core GTest::gtest_main GTest::gtest)
add_test(NAME test_optimization_scaling COMMAND test_optimization_scaling)

add_executable(test_optimization_soft_bounds test_optimization_soft_bounds.cpp)
target_link_libraries(test_optimization_soft_bounds embodik_core GTest::gtest_main GTest::gtest)
add_test(NAME test_optimization_soft_bounds COMMAND test_optimization_soft_bounds)

add_executable(test_bounded_interval test_bounded_interval.cpp)
target_include_directories(test_bounded_interval PRIVATE ${CMAKE_SOURCE_DIR}/cpp_core/src)
target_link_libraries(test_bounded_interval GTest::gtest_main GTest::gtest)
add_test(NAME test_bounded_interval COMMAND test_bounded_interval)

add_executable(test_phase_one_box_certificate test_phase_one_box_certificate.cpp)
target_include_directories(test_phase_one_box_certificate PRIVATE ${CMAKE_SOURCE_DIR}/cpp_core/include)
target_link_libraries(test_phase_one_box_certificate Eigen3::Eigen GTest::gtest_main GTest::gtest)
add_test(NAME test_phase_one_box_certificate COMMAND test_phase_one_box_certificate)

add_executable(test_interval_scalar_kinematics test_interval_scalar_kinematics.cpp)
target_include_directories(test_interval_scalar_kinematics PRIVATE ${CMAKE_SOURCE_DIR}/cpp_core/src)
target_link_libraries(test_interval_scalar_kinematics Eigen3::Eigen GTest::gtest_main GTest::gtest)
add_test(NAME test_interval_scalar_kinematics COMMAND test_interval_scalar_kinematics)

add_executable(test_interval_scalar_state_containment test_interval_scalar_state_containment.cpp)
target_include_directories(test_interval_scalar_state_containment PRIVATE ${CMAKE_SOURCE_DIR}/cpp_core/src)
target_link_libraries(test_interval_scalar_state_containment embodik_core GTest::gtest_main GTest::gtest)
add_test(NAME test_interval_scalar_state_containment COMMAND test_interval_scalar_state_containment)

add_executable(test_interval_com_containment test_interval_com_containment.cpp)
target_include_directories(test_interval_com_containment PRIVATE ${CMAKE_SOURCE_DIR}/cpp_core/src)
target_link_libraries(test_interval_com_containment embodik_core GTest::gtest_main GTest::gtest)
add_test(NAME test_interval_com_containment COMMAND test_interval_com_containment)

add_executable(test_interval_com_derivatives test_interval_com_derivatives.cpp)
target_include_directories(test_interval_com_derivatives PRIVATE ${CMAKE_SOURCE_DIR}/cpp_core/src)
target_link_libraries(test_interval_com_derivatives embodik_core GTest::gtest_main GTest::gtest)
add_test(NAME test_interval_com_derivatives COMMAND test_interval_com_derivatives)

add_executable(test_interval_protected_pose_containment test_interval_protected_pose_containment.cpp)
target_include_directories(test_interval_protected_pose_containment PRIVATE ${CMAKE_SOURCE_DIR}/cpp_core/src)
target_link_libraries(test_interval_protected_pose_containment embodik_core GTest::gtest_main GTest::gtest)
add_test(NAME test_interval_protected_pose_containment COMMAND test_interval_protected_pose_containment)

add_executable(test_interval_primitive_projection test_interval_primitive_projection.cpp)
target_include_directories(test_interval_primitive_projection PRIVATE ${CMAKE_SOURCE_DIR}/cpp_core/src)
target_link_libraries(test_interval_primitive_projection Eigen3::Eigen GTest::gtest_main GTest::gtest)
add_test(NAME test_interval_primitive_projection COMMAND test_interval_primitive_projection)

add_executable(test_interval_support_gap test_interval_support_gap.cpp)
target_include_directories(test_interval_support_gap PRIVATE ${CMAKE_SOURCE_DIR}/cpp_core/src)
target_link_libraries(test_interval_support_gap Eigen3::Eigen GTest::gtest_main GTest::gtest)
add_test(NAME test_interval_support_gap COMMAND test_interval_support_gap)

add_executable(test_interval_collision_catalog test_interval_collision_catalog.cpp)
target_include_directories(test_interval_collision_catalog PRIVATE ${CMAKE_SOURCE_DIR}/cpp_core/src)
target_link_libraries(test_interval_collision_catalog pinocchio::pinocchio GTest::gtest_main GTest::gtest)
add_test(NAME test_interval_collision_catalog COMMAND test_interval_collision_catalog)

add_executable(test_interval_proof test_interval_proof.cpp)
target_include_directories(test_interval_proof PRIVATE ${CMAKE_SOURCE_DIR}/cpp_core/src)
target_link_libraries(test_interval_proof GTest::gtest_main GTest::gtest)
add_test(NAME test_interval_proof COMMAND test_interval_proof)

add_executable(test_interval_collision_motion test_interval_collision_motion.cpp)
target_include_directories(test_interval_collision_motion PRIVATE ${CMAKE_SOURCE_DIR}/cpp_core/src)
target_link_libraries(test_interval_collision_motion pinocchio::pinocchio GTest::gtest_main GTest::gtest)
add_test(NAME test_interval_collision_motion COMMAND test_interval_collision_motion)

# Test executable
add_executable(test_robot_model
    test_robot_model.cpp
)

target_link_libraries(test_robot_model
    embodik_core
    GTest::gtest_main
    GTest::gtest
)

# Add test
add_test(NAME test_robot_model COMMAND test_robot_model)

add_executable(test_robot_model_centroidal
    test_robot_model_centroidal.cpp
)

target_link_libraries(test_robot_model_centroidal
    embodik_core
    GTest::gtest_main
    GTest::gtest
)

add_test(NAME test_robot_model_centroidal
    COMMAND test_robot_model_centroidal
)

add_executable(test_kinematics_solver_header
    test_kinematics_solver_header.cpp
)

target_link_libraries(test_kinematics_solver_header
    embodik_core
)

add_test(NAME test_kinematics_solver_header
    COMMAND test_kinematics_solver_header
)

add_executable(test_hierarchical_linear_solver
    test_hierarchical_linear_solver.cpp
    test_min_error_active_pin_release.cpp
    test_velocity_hard_row_certification.cpp
    test_best_effort_lower_checkpoint.cpp
    test_projected_inverse_cache.cpp
    test_least_squares_quadratic.cpp
    test_numerical_band_trace.cpp
)

target_link_libraries(test_hierarchical_linear_solver
    embodik_core
    GTest::gtest_main
    GTest::gtest
)

add_test(NAME test_hierarchical_linear_solver
    COMMAND test_hierarchical_linear_solver
)

add_executable(test_acceleration_task_differential
    test_acceleration_task_differential.cpp
)

target_link_libraries(test_acceleration_task_differential
    embodik_core
    GTest::gtest_main
    GTest::gtest
)

target_include_directories(test_acceleration_task_differential
    PRIVATE
        ${CMAKE_SOURCE_DIR}/cpp_core/src
)

add_test(NAME test_acceleration_task_differential
    COMMAND test_acceleration_task_differential
)

add_executable(test_velocity_collision_linearization
    test_velocity_collision_linearization.cpp
    test_velocity_task_projection.cpp
    test_collision_acceleration_cache.cpp
)

target_link_libraries(test_velocity_collision_linearization
    embodik_core
    GTest::gtest_main
    GTest::gtest
)

target_include_directories(test_velocity_collision_linearization
    PRIVATE
        ${CMAKE_SOURCE_DIR}/cpp_core/src
)

add_test(NAME test_velocity_collision_linearization
    COMMAND test_velocity_collision_linearization
)

add_executable(test_generalized_constraint_set
    test_generalized_constraint_set.cpp
)

target_link_libraries(test_generalized_constraint_set
    embodik_core
    GTest::gtest_main
    GTest::gtest
)

target_include_directories(test_generalized_constraint_set
    PRIVATE
        ${CMAKE_SOURCE_DIR}/cpp_core/src
)

add_test(NAME test_generalized_constraint_set
    COMMAND test_generalized_constraint_set
)

add_executable(test_acceleration_state_box
    test_acceleration_state_box.cpp
    test_state_box_numerical_braking.cpp
)

target_link_libraries(test_acceleration_state_box
    embodik_core
    GTest::gtest_main
    GTest::gtest
)

target_include_directories(test_acceleration_state_box
    PRIVATE
        ${CMAKE_SOURCE_DIR}/cpp_core/src
)

add_test(NAME test_acceleration_state_box
    COMMAND test_acceleration_state_box
)

add_executable(test_acceleration_solver
    test_acceleration_solver.cpp
)

target_link_libraries(test_acceleration_solver
    embodik_core
    GTest::gtest_main
    GTest::gtest
)

target_include_directories(test_acceleration_solver
    PRIVATE
        ${CMAKE_SOURCE_DIR}/cpp_core/src
)

add_test(NAME test_acceleration_solver
    COMMAND test_acceleration_solver
)

add_executable(test_acceleration_solver_affine_constraints
    test_acceleration_solver_affine_constraints.cpp
)

target_link_libraries(test_acceleration_solver_affine_constraints
    embodik_core
    GTest::gtest_main
    GTest::gtest
)

target_include_directories(test_acceleration_solver_affine_constraints
    PRIVATE
        ${CMAKE_SOURCE_DIR}/cpp_core/src
)

add_test(NAME test_acceleration_solver_affine_constraints
    COMMAND test_acceleration_solver_affine_constraints
)

add_executable(test_acceleration_solver_task_bounds
    test_acceleration_solver_task_bounds.cpp
)

target_link_libraries(test_acceleration_solver_task_bounds
    embodik_core
    GTest::gtest_main
    GTest::gtest
)

target_include_directories(test_acceleration_solver_task_bounds
    PRIVATE
        ${CMAKE_SOURCE_DIR}/cpp_core/src
)

add_test(NAME test_acceleration_solver_task_bounds
    COMMAND test_acceleration_solver_task_bounds
)

add_executable(test_acceleration_solver_centroidal_momentum_rate
    test_acceleration_solver_centroidal_momentum_rate.cpp
)

target_link_libraries(test_acceleration_solver_centroidal_momentum_rate
    embodik_core
    GTest::gtest_main
    GTest::gtest
)

target_include_directories(test_acceleration_solver_centroidal_momentum_rate
    PRIVATE
        ${CMAKE_SOURCE_DIR}/cpp_core/src
)

add_test(NAME test_acceleration_solver_centroidal_momentum_rate
    COMMAND test_acceleration_solver_centroidal_momentum_rate
)

add_executable(test_acceleration_solver_frozen_locks
    test_acceleration_solver_frozen_locks.cpp
)

target_link_libraries(test_acceleration_solver_frozen_locks
    embodik_core
    GTest::gtest_main
    GTest::gtest
)

target_include_directories(test_acceleration_solver_frozen_locks
    PRIVATE
        ${CMAKE_SOURCE_DIR}/cpp_core/src
)

add_test(NAME test_acceleration_solver_frozen_locks
    COMMAND test_acceleration_solver_frozen_locks
)

add_executable(test_acceleration_allocation_transform
    test_acceleration_allocation_transform.cpp
)

target_link_libraries(test_acceleration_allocation_transform
    embodik_core
    GTest::gtest_main
    GTest::gtest
)

target_include_directories(test_acceleration_allocation_transform
    PRIVATE
        ${CMAKE_SOURCE_DIR}/cpp_core/src
)

add_test(NAME test_acceleration_allocation_transform
    COMMAND test_acceleration_allocation_transform
)

add_executable(test_acceleration_solver_allocation
    test_acceleration_solver_allocation.cpp
)

target_link_libraries(test_acceleration_solver_allocation
    embodik_core
    GTest::gtest_main
    GTest::gtest
)

target_include_directories(test_acceleration_solver_allocation
    PRIVATE
        ${CMAKE_SOURCE_DIR}/cpp_core/src
)

add_test(NAME test_acceleration_solver_allocation
    COMMAND test_acceleration_solver_allocation
)

add_executable(test_acceleration_solver_effort
    test_acceleration_solver_effort.cpp
)

target_link_libraries(test_acceleration_solver_effort
    embodik_core
    GTest::gtest_main
    GTest::gtest
)

target_include_directories(test_acceleration_solver_effort
    PRIVATE
        ${CMAKE_SOURCE_DIR}/cpp_core/src
)

add_test(NAME test_acceleration_solver_effort
    COMMAND test_acceleration_solver_effort
)

add_executable(test_acceleration_solver_contact
    test_acceleration_solver_contact.cpp
)

target_link_libraries(test_acceleration_solver_contact
    embodik_core
    GTest::gtest_main
    GTest::gtest
)

target_include_directories(test_acceleration_solver_contact
    PRIVATE
        ${CMAKE_SOURCE_DIR}/cpp_core/src
)

add_test(NAME test_acceleration_solver_contact
    COMMAND test_acceleration_solver_contact
)

add_executable(test_acceleration_solver_velocity_collision_lift
    test_acceleration_solver_velocity_collision_lift.cpp
)

target_link_libraries(test_acceleration_solver_velocity_collision_lift
    embodik_core
    GTest::gtest_main
    GTest::gtest
)

target_include_directories(test_acceleration_solver_velocity_collision_lift
    PRIVATE
        ${CMAKE_SOURCE_DIR}/cpp_core/src
)

add_test(NAME test_acceleration_solver_velocity_collision_lift
    COMMAND test_acceleration_solver_velocity_collision_lift
)

add_executable(test_acceleration_solver_tight_point
    test_acceleration_solver_tight_point.cpp
    test_affine_state_acceptance.cpp
)

target_link_libraries(test_acceleration_solver_tight_point
    embodik_core
    GTest::gtest_main
    GTest::gtest
)

target_include_directories(test_acceleration_solver_tight_point
    PRIVATE
        ${CMAKE_SOURCE_DIR}/cpp_core/src
)

add_test(NAME test_acceleration_solver_tight_point
    COMMAND test_acceleration_solver_tight_point
)

add_executable(test_acceleration_solver_tight_frame_pose
    test_acceleration_solver_tight_frame_pose.cpp
)

target_link_libraries(test_acceleration_solver_tight_frame_pose
    embodik_core
    GTest::gtest_main
    GTest::gtest
)

target_include_directories(test_acceleration_solver_tight_frame_pose
    PRIVATE
        ${CMAKE_SOURCE_DIR}/cpp_core/src
)

add_test(NAME test_acceleration_solver_tight_frame_pose
    COMMAND test_acceleration_solver_tight_frame_pose
)

add_executable(test_acceleration_solver_relative_pose
    test_acceleration_solver_relative_pose.cpp
)

target_link_libraries(test_acceleration_solver_relative_pose
    embodik_core
    GTest::gtest_main
    GTest::gtest
)

target_include_directories(test_acceleration_solver_relative_pose
    PRIVATE
        ${CMAKE_SOURCE_DIR}/cpp_core/src
)

add_test(NAME test_acceleration_solver_relative_pose
    COMMAND test_acceleration_solver_relative_pose
)

add_executable(test_acceleration_solver_torso_pose_bounds
    test_acceleration_solver_torso_pose_bounds.cpp
)

target_link_libraries(test_acceleration_solver_torso_pose_bounds
    embodik_core
    GTest::gtest_main
    GTest::gtest
)

target_include_directories(test_acceleration_solver_torso_pose_bounds
    PRIVATE
        ${CMAKE_SOURCE_DIR}/cpp_core/src
)

add_test(NAME test_acceleration_solver_torso_pose_bounds
    COMMAND test_acceleration_solver_torso_pose_bounds
)

add_executable(test_acceleration_solver_com_support_polygon
    test_acceleration_solver_com_support_polygon.cpp
)

target_link_libraries(test_acceleration_solver_com_support_polygon
    embodik_core
    GTest::gtest_main
    GTest::gtest
)

target_include_directories(test_acceleration_solver_com_support_polygon
    PRIVATE
        ${CMAKE_SOURCE_DIR}/cpp_core/src
)

add_test(NAME test_acceleration_solver_com_support_polygon
    COMMAND test_acceleration_solver_com_support_polygon
)

add_executable(test_acceleration_solver_dynamic_support
    test_acceleration_solver_dynamic_support.cpp
    ${CMAKE_SOURCE_DIR}/cpp_core/src/acceleration_capture_point_constraint.cpp
    ${CMAKE_SOURCE_DIR}/cpp_core/src/acceleration_zmp_constraint.cpp
)

target_link_libraries(test_acceleration_solver_dynamic_support
    embodik_core
    GTest::gtest_main
    GTest::gtest
)

target_include_directories(test_acceleration_solver_dynamic_support
    PRIVATE
        ${CMAKE_SOURCE_DIR}/cpp_core/src
)

add_test(NAME test_acceleration_solver_dynamic_support
    COMMAND test_acceleration_solver_dynamic_support
)

add_executable(test_geometric_constraint_differential
    test_geometric_constraint_differential.cpp
)

target_link_libraries(test_geometric_constraint_differential
    embodik_core
    GTest::gtest_main
    GTest::gtest
)

target_include_directories(test_geometric_constraint_differential
    PRIVATE
        ${CMAKE_SOURCE_DIR}/cpp_core/src
)

add_test(NAME test_geometric_constraint_differential
    COMMAND test_geometric_constraint_differential
)

add_executable(test_collision_constraint_differential
    test_collision_constraint_differential.cpp
)

target_link_libraries(test_collision_constraint_differential
    embodik_core
    GTest::gtest_main
    GTest::gtest
)

target_include_directories(test_collision_constraint_differential
    PRIVATE
        ${CMAKE_SOURCE_DIR}/cpp_core/src
)

add_test(NAME test_collision_constraint_differential
    COMMAND test_collision_constraint_differential
)

add_executable(test_acceleration_solver_native_collision
    test_acceleration_solver_native_collision.cpp
)

target_link_libraries(test_acceleration_solver_native_collision
    embodik_core
    GTest::gtest_main
    GTest::gtest
)

target_include_directories(test_acceleration_solver_native_collision
    PRIVATE
        ${CMAKE_SOURCE_DIR}/cpp_core/src
)

add_test(NAME test_acceleration_solver_native_collision
    COMMAND test_acceleration_solver_native_collision
)

add_executable(test_certified_bend_native
    test_certified_bend_native.cpp
)

target_link_libraries(test_certified_bend_native
    embodik_core
    GTest::gtest_main
    GTest::gtest
)

add_test(NAME test_certified_bend_native
    COMMAND test_certified_bend_native
)

add_executable(test_certified_bend_portfolio_native
    test_certified_bend_portfolio_native.cpp
)

target_link_libraries(test_certified_bend_portfolio_native
    embodik_core
    GTest::gtest_main
    GTest::gtest
)

add_test(NAME test_certified_bend_portfolio_native
    COMMAND test_certified_bend_portfolio_native
)

add_executable(test_shared_constraint_definitions
    test_shared_constraint_definitions.cpp
)

target_link_libraries(test_shared_constraint_definitions
    embodik_core
    GTest::gtest_main
    GTest::gtest
)

add_test(NAME test_shared_constraint_definitions
    COMMAND test_shared_constraint_definitions
)

if(BUILD_PYTHON_BINDINGS)
    find_package(Python COMPONENTS Interpreter REQUIRED)
    add_test(NAME test_python_robot_model
        COMMAND ${Python_EXECUTABLE} -m pytest ${CMAKE_CURRENT_SOURCE_DIR}/test_robot_model.py -v
        WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
    )
    set_tests_properties(test_python_robot_model PROPERTIES
        ENVIRONMENT "PYTHONPATH=${CMAKE_BINARY_DIR}/python_bindings:$ENV{PYTHONPATH}"
    )

    add_test(NAME test_centroidal_binding_exports
        COMMAND ${Python_EXECUTABLE} -m pytest ${CMAKE_CURRENT_SOURCE_DIR}/test_centroidal_binding_exports.py -v
        WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
    )
    set_tests_properties(test_centroidal_binding_exports PROPERTIES
        ENVIRONMENT "PYTHONPATH=${CMAKE_BINARY_DIR}/python_bindings:$ENV{PYTHONPATH}"
    )

    add_test(NAME test_acceleration_dynamic_support_exports
        COMMAND ${Python_EXECUTABLE} -m pytest ${CMAKE_CURRENT_SOURCE_DIR}/test_acceleration_dynamic_support_exports.py -v
        WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
    )
    set_tests_properties(test_acceleration_dynamic_support_exports PROPERTIES
        ENVIRONMENT "PYTHONPATH=${CMAKE_BINARY_DIR}/python_bindings:$ENV{PYTHONPATH}"
    )
endif()
