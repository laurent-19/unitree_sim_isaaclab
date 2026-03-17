# RH56E2 Dexterous Hand USD Files

Universal Scene Description (USD) files for the RH56E2 dexterous robotic hands with integrated force sensors.

## Overview

This directory contains the complete USD representation of the RH56E2 dexterous hands (both left and right), designed for integration with humanoid robots like the Unitree G1-29DOF in Isaac Sim.

## Directory Structure

```
Rh56E2_USD/
├── README.md                           # This file
├── RH56DFTP_L/                        # Left Hand
│   ├── RH56DFTP_L.usd                # Main USD file (8KB)
│   └── configuration/
│       ├── RH56DFTP_L_base.usd       # Visual geometry & meshes (28MB)
│       ├── RH56DFTP_L_physics.usd    # Physics properties (16KB)
│       ├── RH56DFTP_L_robot.usd      # Joint definitions (4KB)
│       └── RH56DFTP_L_sensor.usd     # Sensor configuration (4KB)
└── RH56DFTP_R/                        # Right Hand (mirror structure)
    ├── RH56DFTP_R.usd
    └── configuration/
        ├── RH56DFTP_R_base.usd
        ├── RH56DFTP_R_physics.usd
        ├── RH56DFTP_R_robot.usd
        └── RH56DFTP_R_sensor.usd
```

## Hand Specifications

### Degrees of Freedom (DOF)
- **Per Hand**: 12 DOF
- **Both Hands**: 24 DOF total
- **Fingers**: Index, middle, ring, little (3-4 joints each)
- **Thumb**: 4-5 joints
- **Palm**: Base link with mounting interface

### Force Sensors (Tactile Feedback)
- **17 sensors per hand** (34 total for both hands)
  - 3 sensors per finger (index, middle, ring, little) = 12 sensors
  - 4 sensors for thumb = 4 sensors
  - 1 palm sensor = 1 sensor

### Physical Properties
- **Coordinate System**: Z-up (standard for Isaac Sim)
- **Units**: Meters
- **Total Size**: ~28MB per hand (mostly geometry)

## USD Layer Architecture

Each hand uses a **modular layered USD structure** for flexibility and maintainability:

### 1. Main USD File (`RH56DFTP_*.usd`)
- Entry point that references all configuration layers
- Defines variants (base, joints, sensors)
- Lightweight (8KB)

### 2. Base Configuration (`*_base.usd`)
- **Largest file** (~28MB) containing all visual geometry
- STL meshes for each link
- Collision geometry (convex hulls)
- Material definitions
- Link hierarchy

### 3. Robot Configuration (`*_robot.usd`)
- Joint definitions (revolute joints)
- Joint properties:
  - Position limits (upper/lower)
  - Velocity limits
  - Effort (force/torque) limits
  - Damping and stiffness coefficients
  - Drive parameters
- Mimic joint relationships
- IsaacRobotAPI metadata

### 4. Physics Configuration (`*_physics.usd`)
- RigidBody properties for each link
- Mass and inertia tensors
- Center of mass locations
- PhysicsScene parameters:
  - Solver iterations
  - Collision detection settings (CCD)
  - GPU dynamics configuration
- Articulation root settings
- Break forces/torques

### 5. Sensor Configuration (`*_sensor.usd`)
- Force sensor mounting points
- Sensor metadata
- Integration with IsaacSensor API

## Key Components

### Link Structure

**Left Hand:**
- `l_base_link` - Mounting interface (connects to wrist)
- `left_index_1`, `left_index_2`, `left_index_3`, `left_index_4`
- `left_middle_1`, `left_middle_2`, `left_middle_3`, `left_middle_4`
- `left_ring_1`, `left_ring_2`, `left_ring_3`, `left_ring_4`
- `left_little_1`, `left_little_2`, `left_little_3`, `left_little_4`
- `left_thumb_1`, `left_thumb_2`, `left_thumb_3`, `left_thumb_4`
- `left_plam_casing` - Palm base structure
- `left_*_force_sensor_*` - 17 force sensor links

**Right Hand:**
- Mirror structure with `r_base_link` and `right_*` prefix

### Force Sensor Links

Each finger has 3 force sensors, thumb has 4, plus 1 palm sensor:
```
left_index_force_sensor_1
left_index_force_sensor_2
left_index_force_sensor_3
left_middle_force_sensor_1
...
left_thumb_force_sensor_1
left_thumb_force_sensor_2
left_thumb_force_sensor_3
left_thumb_force_sensor_4
left_plam_force_sensor
```

## Integration with G1-29DOF Robot

### Mounting Points

The hands are designed to attach to the G1 robot's wrist joints:

**Left Hand:**
- `l_base_link` → connects to `left_wrist_yaw_link`

**Right Hand:**
- `r_base_link` → connects to `right_wrist_yaw_link`

### Joint Indices (in merged G1 model)

When integrated with G1-29DOF, the hand joints occupy these indices:

```python
# Right hand joints: 34, 44, 36, 46, 37, 47, 35, 45, 38, 48, 50, 52
# Left hand joints:  29, 39, 31, 41, 32, 42, 30, 40, 33, 43, 49, 51
```

### Force Sensor Pattern Matching

Use these regex patterns in Isaac Lab's `ContactSensorCfg`:

```python
# Left hand force sensors
prim_path="/World/envs/env_.*/Robot/left_rh56e2_hand/left_.*_force_sensor.*"

# Right hand force sensors
prim_path="/World/envs/env_.*/Robot/right_rh56e2_hand/right_.*_force_sensor.*"
```

## Usage

### Viewing in Isaac Sim

```bash
# View left hand
isaacsim RH56DFTP_L/RH56DFTP_L.usd

# View right hand
isaacsim RH56DFTP_R/RH56DFTP_R.usd
```
