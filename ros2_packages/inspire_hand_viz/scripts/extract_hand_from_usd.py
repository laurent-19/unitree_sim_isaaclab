#!/usr/bin/env python3
"""
Extract right hand meshes and joint data from G1 robot USD to create URDF for ROS2 visualization.

This script:
1. Opens the USD stage containing the G1 robot with Inspire Hand
2. Extracts geometry (vertices, faces) for each right hand link in local coordinates
3. Exports STL mesh files
4. Generates a URDF file with proper relative joint transforms

Usage:
    cd ~/develop/unitree_sim_isaaclab/ros2_packages/inspire_hand_viz
    python3 scripts/extract_hand_from_usd.py
"""

import os
import sys
import math
import numpy as np

# USD imports
try:
    from pxr import Usd, UsdGeom, UsdPhysics, Gf, Vt
except ImportError:
    print("ERROR: USD Python bindings not found. Please install USD SDK.")
    print("Try: pip install usd-core")
    sys.exit(1)

# Trimesh for mesh operations
try:
    import trimesh
except ImportError:
    print("ERROR: trimesh not found. Please install it.")
    print("Try: pip install trimesh")
    sys.exit(1)


# Configuration
USD_FILE = "/home/analog/develop/unitree_sim_isaaclab/assets/robots/g1-29dof-inspire-base-fix-usd/g1_29dof_with_inspire_rev_1_0.usd"
OUTPUT_DIR = "/home/analog/develop/unitree_sim_isaaclab/ros2_packages/inspire_hand_viz"
MESH_DIR = os.path.join(OUTPUT_DIR, "meshes", "right")
URDF_FILE = os.path.join(OUTPUT_DIR, "urdf", "inspire_hand_right.urdf")

# Right hand links to extract (13 links)
RIGHT_HAND_LINKS = [
    "right_hand_base_link",
    "R_index_proximal",
    "R_index_intermediate",
    "R_middle_proximal",
    "R_middle_intermediate",
    "R_ring_proximal",
    "R_ring_intermediate",
    "R_pinky_proximal",
    "R_pinky_intermediate",
    "R_thumb_proximal_base",
    "R_thumb_proximal",
    "R_thumb_intermediate",
    "R_thumb_distal",
]

# Joint definitions with limits (from USD analysis)
# Format: (joint_name, parent_link, child_link, axis, lower_limit_deg, upper_limit_deg)
RIGHT_HAND_JOINTS = [
    ("R_index_proximal_joint", "right_hand_base_link", "R_index_proximal", "Y", 0.0, 97.4),
    ("R_index_intermediate_joint", "R_index_proximal", "R_index_intermediate", "Y", 0.0, 97.4),
    ("R_middle_proximal_joint", "right_hand_base_link", "R_middle_proximal", "Y", 0.0, 97.4),
    ("R_middle_intermediate_joint", "R_middle_proximal", "R_middle_intermediate", "Y", 0.0, 97.4),
    ("R_ring_proximal_joint", "right_hand_base_link", "R_ring_proximal", "Y", 0.0, 97.4),
    ("R_ring_intermediate_joint", "R_ring_proximal", "R_ring_intermediate", "Y", 0.0, 97.4),
    ("R_pinky_proximal_joint", "right_hand_base_link", "R_pinky_proximal", "Y", 0.0, 97.4),
    ("R_pinky_intermediate_joint", "R_pinky_proximal", "R_pinky_intermediate", "Y", 0.0, 97.4),
    ("R_thumb_proximal_base_joint", "right_hand_base_link", "R_thumb_proximal_base", "Z", -5.7, 74.5),
    ("R_thumb_proximal_joint", "R_thumb_proximal_base", "R_thumb_proximal", "Y", -5.7, 34.4),
    ("R_thumb_intermediate_joint", "R_thumb_proximal", "R_thumb_intermediate", "Y", 0.0, 45.8),
    ("R_thumb_distal_joint", "R_thumb_intermediate", "R_thumb_distal", "Y", 0.0, 68.8),
]


def get_link_prim(stage, link_name):
    """Get the prim for a link."""
    path = f"/g1_29dof_with_hand_rev_1_0/{link_name}"
    prim = stage.GetPrimAtPath(path)
    if prim.IsValid():
        return prim
    return None


def get_link_world_transform(stage, link_name):
    """Get world transform matrix for a link."""
    prim = get_link_prim(stage, link_name)
    if prim:
        xformable = UsdGeom.Xformable(prim)
        if xformable:
            world_xform = xformable.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            return np.array(world_xform).T  # Transpose for row-major
    return np.eye(4)


def matrix_to_xyz_rpy(matrix):
    """Convert 4x4 transform matrix to xyz and rpy (roll, pitch, yaw)."""
    # Extract translation
    xyz = matrix[:3, 3]

    # Extract rotation (assuming no scaling)
    R = matrix[:3, :3]

    # Convert rotation matrix to Euler angles (XYZ convention)
    # Roll, Pitch, Yaw
    sy = math.sqrt(R[0, 0]**2 + R[1, 0]**2)
    singular = sy < 1e-6

    if not singular:
        roll = math.atan2(R[2, 1], R[2, 2])
        pitch = math.atan2(-R[2, 0], sy)
        yaw = math.atan2(R[1, 0], R[0, 0])
    else:
        roll = math.atan2(-R[1, 2], R[1, 1])
        pitch = math.atan2(-R[2, 0], sy)
        yaw = 0

    return xyz, np.array([roll, pitch, yaw])


def compute_relative_transform(parent_world, child_world):
    """Compute relative transform from parent to child in parent's frame."""
    # T_child_in_parent = inv(T_parent_world) @ T_child_world
    parent_inv = np.linalg.inv(parent_world)
    relative = parent_inv @ child_world
    return relative


def find_mesh_prims_for_link(stage, link_name):
    """Find visual mesh prims for a link."""
    meshes = []

    # Only look at visuals, not collisions
    visual_path = f"/g1_29dof_with_hand_rev_1_0/{link_name}/visuals"
    prim = stage.GetPrimAtPath(visual_path)

    if prim.IsValid():
        for descendant in Usd.PrimRange(prim):
            if descendant.IsA(UsdGeom.Mesh):
                meshes.append(descendant)

    return meshes


def extract_mesh_from_prim(mesh_prim):
    """Extract vertices and faces from a USD Mesh prim."""
    mesh = UsdGeom.Mesh(mesh_prim)

    # Get points (vertices)
    points_attr = mesh.GetPointsAttr()
    if not points_attr:
        return None, None
    points = points_attr.Get()
    if points is None or len(points) == 0:
        return None, None

    vertices = np.array([[p[0], p[1], p[2]] for p in points])

    # Get face vertex indices
    face_vertex_indices_attr = mesh.GetFaceVertexIndicesAttr()
    face_vertex_counts_attr = mesh.GetFaceVertexCountsAttr()

    if not face_vertex_indices_attr or not face_vertex_counts_attr:
        return vertices, None

    face_vertex_indices = face_vertex_indices_attr.Get()
    face_vertex_counts = face_vertex_counts_attr.Get()

    if face_vertex_indices is None or face_vertex_counts is None:
        return vertices, None

    # Convert to triangles
    faces = []
    idx = 0
    for count in face_vertex_counts:
        if count == 3:
            faces.append([face_vertex_indices[idx], face_vertex_indices[idx+1], face_vertex_indices[idx+2]])
        elif count == 4:
            # Triangulate quad
            faces.append([face_vertex_indices[idx], face_vertex_indices[idx+1], face_vertex_indices[idx+2]])
            faces.append([face_vertex_indices[idx], face_vertex_indices[idx+2], face_vertex_indices[idx+3]])
        elif count > 4:
            # Fan triangulation for polygons
            for i in range(1, count - 1):
                faces.append([face_vertex_indices[idx], face_vertex_indices[idx+i], face_vertex_indices[idx+i+1]])
        idx += count

    faces = np.array(faces)
    return vertices, faces


def get_mesh_local_transform(mesh_prim, link_prim):
    """Get transform of mesh relative to link."""
    mesh_xform = UsdGeom.Xformable(mesh_prim)
    link_xform = UsdGeom.Xformable(link_prim)

    if mesh_xform and link_xform:
        mesh_world = np.array(mesh_xform.ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
        link_world = np.array(link_xform.ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
        link_inv = np.linalg.inv(link_world)
        return link_inv @ mesh_world
    return np.eye(4)


def extract_and_save_mesh(stage, link_name, output_path):
    """Extract mesh for a link in the link's local coordinate frame."""
    link_prim = get_link_prim(stage, link_name)
    if not link_prim:
        print(f"  WARNING: Link prim not found: {link_name}")
        return False

    mesh_prims = find_mesh_prims_for_link(stage, link_name)
    if not mesh_prims:
        print(f"  WARNING: No mesh prims found for {link_name}")
        return False

    # Get link's world transform (we'll transform meshes to link-local coords)
    link_world = get_link_world_transform(stage, link_name)
    link_inv = np.linalg.inv(link_world)

    combined_mesh = None

    for mesh_prim in mesh_prims:
        vertices, faces = extract_mesh_from_prim(mesh_prim)

        if vertices is None or len(vertices) == 0:
            continue
        if faces is None or len(faces) == 0:
            continue

        # Get mesh world transform
        mesh_xform = UsdGeom.Xformable(mesh_prim)
        mesh_world = np.array(mesh_xform.ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T

        # Transform vertices to link-local coordinates
        # v_local = link_inv @ mesh_world @ v
        total_xform = link_inv @ mesh_world

        # Apply transform to vertices
        ones = np.ones((vertices.shape[0], 1))
        vertices_h = np.hstack([vertices, ones])
        transformed = (total_xform @ vertices_h.T).T[:, :3]

        try:
            mesh = trimesh.Trimesh(vertices=transformed, faces=faces)
            if combined_mesh is None:
                combined_mesh = mesh
            else:
                combined_mesh = trimesh.util.concatenate([combined_mesh, mesh])
        except Exception as e:
            print(f"    Error creating mesh: {e}")
            continue

    if combined_mesh is None:
        print(f"  WARNING: Could not create mesh for {link_name}")
        return False

    # Export as STL
    try:
        combined_mesh.export(output_path, file_type='stl')
        print(f"  Saved: {os.path.basename(output_path)} ({len(combined_mesh.vertices)} vertices, {len(combined_mesh.faces)} faces)")
        return True
    except Exception as e:
        print(f"  ERROR exporting {link_name}: {e}")
        return False


def generate_urdf(stage):
    """Generate URDF content for the right hand with relative joint transforms."""

    # Get world transforms for all links
    link_transforms = {}
    for link_name in RIGHT_HAND_LINKS:
        link_transforms[link_name] = get_link_world_transform(stage, link_name)

    # For the base link, we want it at origin - compute offset
    base_world = link_transforms["right_hand_base_link"]
    base_inv = np.linalg.inv(base_world)

    # Adjust all transforms to be relative to base link at origin
    for link_name in RIGHT_HAND_LINKS:
        link_transforms[link_name] = base_inv @ link_transforms[link_name]

    rel_mesh_path = "package://inspire_hand_viz/meshes/right"

    urdf_lines = []
    urdf_lines.append('<?xml version="1.0"?>')
    urdf_lines.append('<robot name="inspire_hand_right">')
    urdf_lines.append('')
    urdf_lines.append('  <!-- Inspire Hand Right - Extracted from G1 Robot USD -->')
    urdf_lines.append('  <!-- 13 Links, 12 Revolute Joints -->')
    urdf_lines.append('')

    # Generate link elements
    urdf_lines.append('  <!-- ==================== LINKS ==================== -->')
    urdf_lines.append('')

    for link_name in RIGHT_HAND_LINKS:
        mesh_file = f"{rel_mesh_path}/{link_name}.stl"

        urdf_lines.append(f'  <link name="{link_name}">')
        urdf_lines.append('    <visual>')
        urdf_lines.append('      <origin xyz="0 0 0" rpy="0 0 0"/>')
        urdf_lines.append('      <geometry>')
        urdf_lines.append(f'        <mesh filename="{mesh_file}"/>')
        urdf_lines.append('      </geometry>')
        urdf_lines.append('      <material name="hand_material">')
        urdf_lines.append('        <color rgba="0.8 0.8 0.8 1.0"/>')
        urdf_lines.append('      </material>')
        urdf_lines.append('    </visual>')
        urdf_lines.append('  </link>')
        urdf_lines.append('')

    # Generate joint elements
    urdf_lines.append('  <!-- ==================== JOINTS ==================== -->')
    urdf_lines.append('')

    for joint_name, parent, child, axis, lower_deg, upper_deg in RIGHT_HAND_JOINTS:
        # Convert degrees to radians
        lower_rad = math.radians(lower_deg)
        upper_rad = math.radians(upper_deg)

        # Get relative transform from parent to child
        parent_xform = link_transforms[parent]
        child_xform = link_transforms[child]
        relative_xform = compute_relative_transform(parent_xform, child_xform)

        xyz, rpy = matrix_to_xyz_rpy(relative_xform)

        # Axis vector based on axis letter
        axis_map = {"X": "1 0 0", "Y": "0 1 0", "Z": "0 0 1"}
        axis_vec = axis_map.get(axis, "0 1 0")

        urdf_lines.append(f'  <joint name="{joint_name}" type="revolute">')
        urdf_lines.append(f'    <parent link="{parent}"/>')
        urdf_lines.append(f'    <child link="{child}"/>')
        urdf_lines.append(f'    <origin xyz="{xyz[0]:.6f} {xyz[1]:.6f} {xyz[2]:.6f}" rpy="{rpy[0]:.6f} {rpy[1]:.6f} {rpy[2]:.6f}"/>')
        urdf_lines.append(f'    <axis xyz="{axis_vec}"/>')
        urdf_lines.append(f'    <limit lower="{lower_rad:.6f}" upper="{upper_rad:.6f}" effort="10" velocity="3.14"/>')
        urdf_lines.append('  </joint>')
        urdf_lines.append('')

    urdf_lines.append('</robot>')

    return '\n'.join(urdf_lines)


def main():
    print("=" * 60)
    print("Inspire Hand USD Extractor")
    print("=" * 60)

    # Check if USD file exists
    if not os.path.exists(USD_FILE):
        print(f"ERROR: USD file not found: {USD_FILE}")
        sys.exit(1)

    # Create output directories
    os.makedirs(MESH_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(URDF_FILE), exist_ok=True)

    # Open USD stage
    print(f"\nOpening USD: {USD_FILE}")
    stage = Usd.Stage.Open(USD_FILE)
    if not stage:
        print("ERROR: Failed to open USD stage")
        sys.exit(1)

    # Extract meshes
    print("\n" + "=" * 60)
    print("Extracting Meshes (in link-local coordinates)")
    print("=" * 60)

    extracted_count = 0
    for link_name in RIGHT_HAND_LINKS:
        output_path = os.path.join(MESH_DIR, f"{link_name}.stl")
        print(f"\nExtracting: {link_name}")

        if extract_and_save_mesh(stage, link_name, output_path):
            extracted_count += 1

    print(f"\n{extracted_count}/{len(RIGHT_HAND_LINKS)} meshes extracted")

    # Generate URDF
    print("\n" + "=" * 60)
    print("Generating URDF (with relative joint transforms)")
    print("=" * 60)

    urdf_content = generate_urdf(stage)

    with open(URDF_FILE, 'w') as f:
        f.write(urdf_content)

    print(f"\nURDF saved: {URDF_FILE}")

    # Summary
    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    print(f"Meshes: {extracted_count}/{len(RIGHT_HAND_LINKS)}")
    print(f"Joints: {len(RIGHT_HAND_JOINTS)}")
    print(f"\nOutput directory: {OUTPUT_DIR}")
    print("\nTo build and run:")
    print("  cd ~/develop/unitree_sim_isaaclab/ros2_packages")
    print("  colcon build --packages-select inspire_hand_viz")
    print("  source install/setup.bash")
    print("  ros2 launch inspire_hand_viz display.launch.py")


if __name__ == "__main__":
    main()
