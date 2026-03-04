cmake_minimum_required(VERSION 3.10)
project(inspire_hand_viz)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)

# Install directories
install(DIRECTORY
  urdf
  meshes
  launch
  rviz
  config
  scripts
  DESTINATION share/${PROJECT_NAME}
)

ament_package()
