#!/usr/bin/env python3
"""
Interactive STEP Part Classifier for RH56DFTP Hand

This script loads a STEP file, displays each part in a 3D viewer,
and allows the user to assign parts to URDF links interactively.

Usage:
    python3 classify_step_parts.py [--step-file PATH] [--resume]

Requirements:
    pip install cadquery-ocp trimesh numpy
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np

# Try to import required libraries
try:
    from OCP.STEPControl import STEPControl_Reader
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopAbs import TopAbs_SOLID, TopAbs_FACE
    from OCP.TopoDS import TopoDS
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.TopLoc import TopLoc_Location
    from OCP.BRep import BRep_Tool
    from OCP.BRepBndLib import BRepBndLib
    from OCP.Bnd import Bnd_Box
    from OCP.gp import gp_Pnt
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    HAS_OCP = True
except ImportError as e:
    HAS_OCP = False
    print(f"Warning: cadquery-ocp not found. Install with: pip install cadquery-ocp ({e})")

try:
    import trimesh
    HAS_TRIMESH = True
except ImportError:
    HAS_TRIMESH = False
    print("Warning: trimesh not found. Install with: pip install trimesh")

# RH56DFTP Link definitions (13 links)
LINKS = [
    "base_link",        # 1 - palm assembly
    "right_thumb_1",    # 2 - thumb rotation base
    "right_thumb_2",    # 3 - thumb proximal
    "right_thumb_3",    # 4 - thumb intermediate
    "right_thumb_4",    # 5 - thumb distal (tip)
    "right_index_1",    # 6 - index proximal
    "right_index_2",    # 7 - index distal
    "right_middle_1",   # 8 - middle proximal
    "right_middle_2",   # 9 - middle distal
    "right_ring_1",     # 10 - ring proximal
    "right_ring_2",     # 11 - ring distal
    "right_little_1",   # 12 - little proximal
    "right_little_2",   # 13 - little distal
]

# Colors for different links (for visualization)
LINK_COLORS = {
    "base_link": [0.7, 0.7, 0.7, 1.0],
    "right_thumb_1": [1.0, 0.3, 0.3, 1.0],
    "right_thumb_2": [1.0, 0.4, 0.4, 1.0],
    "right_thumb_3": [1.0, 0.5, 0.5, 1.0],
    "right_thumb_4": [1.0, 0.6, 0.6, 1.0],
    "right_index_1": [0.3, 1.0, 0.3, 1.0],
    "right_index_2": [0.4, 1.0, 0.4, 1.0],
    "right_middle_1": [0.3, 0.3, 1.0, 1.0],
    "right_middle_2": [0.4, 0.4, 1.0, 1.0],
    "right_ring_1": [1.0, 1.0, 0.3, 1.0],
    "right_ring_2": [1.0, 1.0, 0.4, 1.0],
    "right_little_1": [1.0, 0.3, 1.0, 1.0],
    "right_little_2": [1.0, 0.4, 1.0, 1.0],
}


def get_default_paths():
    """Get default paths relative to script location."""
    script_dir = Path(__file__).parent.parent
    return {
        "step_file": script_dir.parent / "RH56DFTP-0R.STEP",
        "config_dir": script_dir / "config",
        "meshes_dir": script_dir / "meshes" / "right",
        "assignments_file": script_dir / "config" / "part_assignments.json",
    }


def shape_to_trimesh(shape) -> Optional[trimesh.Trimesh]:
    """Convert an OCP shape to a trimesh mesh."""
    if not HAS_OCP or not HAS_TRIMESH:
        return None

    # Mesh the shape
    mesh = BRepMesh_IncrementalMesh(shape, 0.1, False, 0.5, True)
    mesh.Perform()

    vertices = []
    faces = []
    vertex_index = 0

    # Explore faces
    explorer = TopExp_Explorer(shape, TopAbs_FACE)
    while explorer.More():
        face = TopoDS.Face_s(explorer.Current())
        location = TopLoc_Location()
        triangulation = BRep_Tool.Triangulation_s(face, location)

        if triangulation is not None:
            # Get transformation
            transform = location.Transformation()

            # Get vertices
            face_vertices = []
            for i in range(1, triangulation.NbNodes() + 1):
                node = triangulation.Node(i)
                # Apply transformation
                pnt = node.Transformed(transform)
                face_vertices.append([pnt.X(), pnt.Y(), pnt.Z()])

            # Get triangles
            for i in range(1, triangulation.NbTriangles() + 1):
                tri = triangulation.Triangle(i)
                n1, n2, n3 = tri.Get()
                # Adjust indices to be 0-based and offset by current vertex count
                faces.append([n1 - 1 + vertex_index, n2 - 1 + vertex_index, n3 - 1 + vertex_index])

            vertices.extend(face_vertices)
            vertex_index += len(face_vertices)

        explorer.Next()

    if len(vertices) == 0 or len(faces) == 0:
        return None

    return trimesh.Trimesh(vertices=np.array(vertices), faces=np.array(faces))


def get_shape_properties(shape) -> Dict:
    """Get bounding box and centroid of a shape."""
    if not HAS_OCP:
        return {}

    # Bounding box
    bbox = Bnd_Box()
    BRepBndLib.Add_s(shape, bbox)
    xmin, ymin, zmin, xmax, ymax, zmax = bbox.Get()

    # Volume and centroid
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, props)
    centroid = props.CentreOfMass()

    return {
        "bbox_min": [xmin, ymin, zmin],
        "bbox_max": [xmax, ymax, zmax],
        "size": [xmax - xmin, ymax - ymin, zmax - zmin],
        "centroid": [centroid.X(), centroid.Y(), centroid.Z()],
        "volume": props.Mass(),
    }


def load_step_file(filepath: str) -> List:
    """Load STEP file and return list of solid shapes."""
    if not HAS_OCP:
        print("Error: cadquery-ocp is required to load STEP files")
        sys.exit(1)

    print(f"Loading STEP file: {filepath}")
    reader = STEPControl_Reader()
    status = reader.ReadFile(str(filepath))

    if status != IFSelect_RetDone:
        print(f"Error: Failed to read STEP file. Status: {status}")
        sys.exit(1)

    reader.TransferRoots()
    shape = reader.OneShape()

    # Extract all solids
    solids = []
    explorer = TopExp_Explorer(shape, TopAbs_SOLID)
    while explorer.More():
        solids.append(explorer.Current())
        explorer.Next()

    print(f"Found {len(solids)} solid parts")
    return solids


def load_assignments(filepath: str) -> Dict[int, str]:
    """Load existing part assignments from JSON file."""
    if os.path.exists(filepath):
        with open(filepath, 'r') as f:
            data = json.load(f)
            # Convert string keys back to integers
            return {int(k): v for k, v in data.get("assignments", {}).items()}
    return {}


def save_assignments(filepath: str, assignments: Dict[int, str], total_parts: int):
    """Save part assignments to JSON file."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    data = {
        "total_parts": total_parts,
        "assigned_count": len(assignments),
        "assignments": {str(k): v for k, v in assignments.items()},
    }
    with open(filepath, 'w') as f:
        json.dump(data, f, indent=2)
    print(f"Saved {len(assignments)} assignments to {filepath}")


def print_link_options():
    """Print the link options for user reference."""
    print("\n--- Link Options ---")
    for i, link in enumerate(LINKS, 1):
        print(f"  [{i:2d}] {link}")
    print("  [s]  Skip this part")
    print("  [b]  Assign to base_link (shortcut for 1)")
    print("  [v]  View all assigned parts")
    print("  [u]  Undo last assignment")
    print("  [q]  Quit and save")
    print("--------------------\n")


def show_part_3d(mesh: trimesh.Trimesh, part_index: int, total_parts: int,
                 context_meshes: List[Tuple[trimesh.Trimesh, str]] = None,
                 current_part_name: str = None):
    """Display a part in 3D viewer with optional context."""
    if not HAS_TRIMESH:
        print("Error: trimesh is required for 3D visualization")
        return

    scene = trimesh.Scene()

    # Add context meshes (already assigned parts) with their colors
    if context_meshes:
        for ctx_mesh, link_name in context_meshes:
            if ctx_mesh is not None:
                ctx_mesh_copy = ctx_mesh.copy()
                color = LINK_COLORS.get(link_name, [0.5, 0.5, 0.5, 0.3])
                ctx_mesh_copy.visual.face_colors = [int(c * 255) for c in color[:3]] + [100]
                scene.add_geometry(ctx_mesh_copy, node_name=link_name)

    # Add current part highlighted in bright color
    if mesh is not None:
        mesh_copy = mesh.copy()
        mesh_copy.visual.face_colors = [255, 100, 0, 255]  # Orange highlight
        scene.add_geometry(mesh_copy, node_name=f"CURRENT_PART_{part_index}")

    # Show the scene
    print(f"\n[3D Viewer] Showing part {part_index + 1}/{total_parts}")
    print("Close the viewer window to continue...")

    try:
        scene.show(caption=f"Part {part_index + 1}/{total_parts} - Close window to continue")
    except Exception as e:
        print(f"Warning: Could not display 3D viewer: {e}")
        print("Continuing without visualization...")


def show_all_assigned_parts(parts: List, meshes: List[trimesh.Trimesh],
                            assignments: Dict[int, str]):
    """Show all assigned parts in 3D viewer with link colors."""
    if not HAS_TRIMESH:
        print("Error: trimesh is required for 3D visualization")
        return

    scene = trimesh.Scene()

    for part_idx, link_name in assignments.items():
        if part_idx < len(meshes) and meshes[part_idx] is not None:
            mesh_copy = meshes[part_idx].copy()
            color = LINK_COLORS.get(link_name, [0.5, 0.5, 0.5, 1.0])
            mesh_copy.visual.face_colors = [int(c * 255) for c in color]
            scene.add_geometry(mesh_copy, node_name=f"{link_name}_{part_idx}")

    if len(assignments) == 0:
        print("No parts assigned yet.")
        return

    print(f"\n[3D Viewer] Showing {len(assignments)} assigned parts")
    print("Color legend:")
    for link, color in LINK_COLORS.items():
        if any(l == link for l in assignments.values()):
            print(f"  {link}: RGB({int(color[0]*255)}, {int(color[1]*255)}, {int(color[2]*255)})")

    try:
        scene.show(caption="All Assigned Parts - Close window to continue")
    except Exception as e:
        print(f"Warning: Could not display 3D viewer: {e}")


def export_merged_meshes(parts: List, meshes: List[trimesh.Trimesh],
                         assignments: Dict[int, str], output_dir: str,
                         scale: float = 0.001):
    """Merge parts by link assignment and export STL files.

    Args:
        scale: Scale factor to apply (default 0.001 for mm to meters)
    """
    if not HAS_TRIMESH:
        print("Error: trimesh is required for mesh export")
        return

    os.makedirs(output_dir, exist_ok=True)
    print(f"Applying scale factor: {scale} (mm to meters)")

    # Group meshes by link (scale each mesh)
    link_meshes: Dict[str, List[trimesh.Trimesh]] = {link: [] for link in LINKS}

    for part_idx, link_name in assignments.items():
        if part_idx < len(meshes) and meshes[part_idx] is not None:
            scaled_mesh = meshes[part_idx].copy()
            scaled_mesh.apply_scale(scale)
            link_meshes[link_name].append(scaled_mesh)

    # Merge and export each link
    exported_count = 0
    for link_name, mesh_list in link_meshes.items():
        if len(mesh_list) == 0:
            print(f"  Warning: No parts assigned to {link_name}")
            continue

        # Merge meshes
        if len(mesh_list) == 1:
            merged = mesh_list[0]
        else:
            merged = trimesh.util.concatenate(mesh_list)

        # Export to STL
        output_path = os.path.join(output_dir, f"{link_name}.stl")
        merged.export(output_path, file_type='stl')
        print(f"  Exported: {link_name}.stl ({len(mesh_list)} parts, {len(merged.vertices)} vertices)")
        exported_count += 1

    print(f"\nExported {exported_count} STL files to {output_dir}")


def interactive_classify(parts: List, meshes: List[trimesh.Trimesh],
                        assignments: Dict[int, str],
                        assignments_file: str) -> Dict[int, str]:
    """Interactive classification loop."""
    history = []  # For undo functionality

    print(f"\n{'='*60}")
    print("Interactive Part Classification")
    print(f"{'='*60}")
    print(f"Total parts: {len(parts)}")
    print(f"Already assigned: {len(assignments)}")
    print(f"Remaining: {len(parts) - len(assignments)}")
    print_link_options()

    for i in range(len(parts)):
        if i in assignments:
            continue

        # Get part properties
        props = get_shape_properties(parts[i])

        # Build context meshes (already assigned)
        context = [(meshes[idx], link) for idx, link in assignments.items()
                   if idx < len(meshes)]

        # Show 3D visualization
        show_part_3d(meshes[i], i, len(parts), context)

        # Print part info
        print(f"\n--- Part {i + 1}/{len(parts)} ---")
        if props:
            print(f"Centroid: ({props['centroid'][0]:.4f}, {props['centroid'][1]:.4f}, {props['centroid'][2]:.4f})")
            print(f"Size: ({props['size'][0]:.4f}, {props['size'][1]:.4f}, {props['size'][2]:.4f})")
            print(f"Volume: {props['volume']:.6f}")

        # Get user input
        while True:
            choice = input("Assign to [1-13/s/b/v/u/q]: ").strip().lower()

            if choice == 'q':
                save_assignments(assignments_file, assignments, len(parts))
                return assignments
            elif choice == 's':
                print(f"Skipped part {i + 1}")
                break
            elif choice == 'b':
                assignments[i] = "base_link"
                history.append(i)
                print(f"Assigned part {i + 1} to base_link")
                break
            elif choice == 'v':
                show_all_assigned_parts(parts, meshes, assignments)
                continue
            elif choice == 'u':
                if history:
                    last_idx = history.pop()
                    del assignments[last_idx]
                    print(f"Undid assignment for part {last_idx + 1}")
                else:
                    print("Nothing to undo")
                continue
            else:
                try:
                    link_idx = int(choice) - 1
                    if 0 <= link_idx < len(LINKS):
                        assignments[i] = LINKS[link_idx]
                        history.append(i)
                        print(f"Assigned part {i + 1} to {LINKS[link_idx]}")
                        break
                    else:
                        print(f"Invalid link number. Enter 1-{len(LINKS)}")
                except ValueError:
                    print("Invalid input. Enter a number 1-13, 's' to skip, 'b' for base, 'v' to view, 'u' to undo, or 'q' to quit")

        # Auto-save every 5 assignments
        if len(history) % 5 == 0 and len(history) > 0:
            save_assignments(assignments_file, assignments, len(parts))

    return assignments


def main():
    parser = argparse.ArgumentParser(description="Interactive STEP part classifier for RH56DFTP hand")
    parser.add_argument("--step-file", type=str, help="Path to STEP file")
    parser.add_argument("--resume", action="store_true", help="Resume from previous session")
    parser.add_argument("--export-only", action="store_true", help="Export meshes from existing assignments")
    parser.add_argument("--view-all", action="store_true", help="View all assigned parts")
    parser.add_argument("--export-individual", action="store_true",
                        help="Export all parts as individual STL files for external viewing")
    parser.add_argument("--export-assembly", action="store_true",
                        help="Export entire assembly as single STL to verify scale/orientation")
    args = parser.parse_args()

    # Check dependencies
    if not HAS_OCP:
        print("Error: cadquery-ocp is required. Install with: pip install cadquery-ocp")
        sys.exit(1)
    if not HAS_TRIMESH:
        print("Error: trimesh is required. Install with: pip install trimesh")
        sys.exit(1)

    # Get paths
    paths = get_default_paths()
    step_file = args.step_file or str(paths["step_file"])
    assignments_file = str(paths["assignments_file"])
    meshes_dir = str(paths["meshes_dir"])

    # Load STEP file
    parts = load_step_file(step_file)

    # Convert parts to trimesh
    print("Converting parts to meshes...")
    meshes = []
    for i, part in enumerate(parts):
        mesh = shape_to_trimesh(part)
        meshes.append(mesh)
        if (i + 1) % 10 == 0:
            print(f"  Converted {i + 1}/{len(parts)} parts")
    print(f"Converted {len(meshes)} parts to meshes")

    # Load existing assignments
    assignments = {}
    if args.resume or args.export_only or args.view_all:
        assignments = load_assignments(assignments_file)
        print(f"Loaded {len(assignments)} existing assignments")

    # View all mode
    if args.view_all:
        show_all_assigned_parts(parts, meshes, assignments)
        return

    # Export entire assembly as single mesh
    if args.export_assembly:
        print("\nExporting entire assembly as single mesh...")
        print("(Scaled from mm to meters: 0.001)")
        valid_meshes = [m.copy() for m in meshes if m is not None]
        for m in valid_meshes:
            m.apply_scale(0.001)
        assembly = trimesh.util.concatenate(valid_meshes)
        output_path = os.path.join(meshes_dir, "full_assembly.stl")
        assembly.export(output_path, file_type='stl')
        print(f"Exported: {output_path}")
        print(f"Bounds: {assembly.bounds}")
        print(f"Centroid: {assembly.centroid}")
        print("\nLoad this in RViz alongside the TF to verify orientation.")
        return

    # Export individual parts mode (for external viewing)
    if args.export_individual:
        individual_dir = os.path.join(os.path.dirname(meshes_dir), "individual_parts")
        os.makedirs(individual_dir, exist_ok=True)
        print(f"\nExporting {len(meshes)} individual parts to {individual_dir}")
        print("(Scaled from mm to meters: 0.001)")
        for i, mesh in enumerate(meshes):
            if mesh is not None:
                # Scale from mm to meters
                scaled_mesh = mesh.copy()
                scaled_mesh.apply_scale(0.001)
                props = get_shape_properties(parts[i])
                output_path = os.path.join(individual_dir, f"part_{i:02d}.stl")
                scaled_mesh.export(output_path, file_type='stl')
                # Show centroid in meters
                cx, cy, cz = props['centroid'][0]*0.001, props['centroid'][1]*0.001, props['centroid'][2]*0.001
                print(f"  part_{i:02d}.stl - centroid: ({cx:.4f}, {cy:.4f}, {cz:.4f})m")
        print(f"\nExported {len(meshes)} parts. View in MeshLab/Blender and create assignments JSON manually.")
        print(f"Assignments file: {assignments_file}")
        return

    # Export only mode
    if args.export_only:
        if len(assignments) == 0:
            print("Error: No assignments found. Run interactive classification first.")
            sys.exit(1)
        print(f"\nExporting meshes based on {len(assignments)} assignments...")
        export_merged_meshes(parts, meshes, assignments, meshes_dir)
        return

    # Interactive classification
    assignments = interactive_classify(parts, meshes, assignments, assignments_file)

    # Final save
    save_assignments(assignments_file, assignments, len(parts))

    # Summary
    print(f"\n{'='*60}")
    print("Classification Summary")
    print(f"{'='*60}")
    link_counts = {}
    for link_name in assignments.values():
        link_counts[link_name] = link_counts.get(link_name, 0) + 1
    for link, count in sorted(link_counts.items()):
        print(f"  {link}: {count} parts")
    print(f"\nTotal assigned: {len(assignments)}/{len(parts)}")

    # Ask to export
    if len(assignments) > 0:
        export = input("\nExport merged meshes now? [y/N]: ").strip().lower()
        if export == 'y':
            export_merged_meshes(parts, meshes, assignments, meshes_dir)


if __name__ == "__main__":
    main()
