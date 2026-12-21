cmake_minimum_required(VERSION 3.20)

include(FetchContent)

# Example programs for Euler library
set(EXAMPLE_PROGRAMS
    01_vector_basics
    02_matrix_operations
    03_quaternion_rotations
    04_angle_types
    05_complex_numbers
    06_expression_templates
    07_random_generation
    08_3d_graphics_pipeline
    09_coordinates
    config_demo
    dda_demo
)

# Create executable for each example
foreach(example ${EXAMPLE_PROGRAMS})
    add_executable(${example} ${example}.cc)
    target_link_libraries(${example} PRIVATE euler::euler)
    
    # Set output directory for examples
    set_target_properties(${example} PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/examples"
    )
endforeach()

# Create a custom target to build all examples
add_custom_target(examples
    DEPENDS ${EXAMPLE_PROGRAMS}
    COMMENT "Building all example programs"
)

# Optionally add examples to CTest
if(BUILD_TESTING)
    foreach(example ${EXAMPLE_PROGRAMS})
        add_test(
            NAME example_${example}
            COMMAND ${example}
            WORKING_DIRECTORY "${CMAKE_BINARY_DIR}/examples"
        )
    endforeach()
endif()
