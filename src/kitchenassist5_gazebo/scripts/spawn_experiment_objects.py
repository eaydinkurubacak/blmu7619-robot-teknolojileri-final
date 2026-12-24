#!/usr/bin/env python3
"""Spawn static experiment objects from layout_expX.yaml into Gazebo Jetty.

Clears any existing obj_* models from the target Gazebo world first, then
generates exact primitive SDF models (cylinder/box resting on z=0) and spawns
them via ros_gz_sim create.
"""

import argparse
import subprocess
import sys
import time

from kitchenassist5_gazebo.scene_provider import GeometryObject, load_layout


def _wait_for_world_service(world_name: str, timeout_sec: float = 60.0) -> bool:
    target = f'/world/{world_name}/create'
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_sec:
        try:
            res = subprocess.run(
                ['gz', 'service', '-l'],
                capture_output=True,
                text=True,
                timeout=5.0,
            )
            if res.returncode == 0:
                services = {line.strip() for line in res.stdout.splitlines()}
                if target in services:
                    return True
        except subprocess.TimeoutExpired:
            pass
        time.sleep(0.5)
    return False


def _remove_existing_objects(world_name: str, obj_ids) -> None:
    """Remove any leftover experiment object entities from Gazebo if present."""
    list_res = subprocess.run(
        ['gz', 'model', '--list'],
        capture_output=True,
        text=True,
    )
    existing = set()
    if list_res.returncode == 0:
        for line in list_res.stdout.splitlines():
            name = line.strip().lstrip('-').strip()
            if name:
                existing.add(name)

    targets = [oid for oid in obj_ids if oid in existing]
    for extra in sorted(existing):
        if extra.startswith('obj_') and extra not in targets:
            targets.append(extra)

    for name in targets:
        print(f'[spawn_experiment_objects] Removing leftover entity: {name}', flush=True)
        subprocess.run(
            [
                'gz', 'service',
                '-s', f'/world/{world_name}/remove',
                '--reqtype', 'gz.msgs.Entity',
                '--reptype', 'gz.msgs.Boolean',
                '--timeout', '3000',
                '--req', f'name: "{name}" type: MODEL',
            ],
            capture_output=True,
            text=True,
        )


def _build_sdf(obj: GeometryObject) -> str:
    r, g, b, a = obj.color
    if obj.shape == 'cylinder':
        geom_xml = (
            f'<cylinder><radius>{obj.radius:.6f}</radius>'
            f'<length>{obj.height:.6f}</length></cylinder>'
        )
    elif obj.shape == 'box':
        geom_xml = (
            f'<box><size>{obj.sx:.6f} {obj.sy:.6f} {obj.height:.6f}</size></box>'
        )
    else:
        raise ValueError(f'Unsupported shape: {obj.shape}')

    return (
        '<?xml version="1.0" ?>'
        '<sdf version="1.9">'
        f'<model name="{obj.obj_id}">'
        '<static>true</static>'
        '<pose>0 0 0 0 0 0</pose>'
        '<link name="link">'
        f'<collision name="collision"><geometry>{geom_xml}</geometry></collision>'
        f'<visual name="visual"><geometry>{geom_xml}</geometry>'
        f'<material><ambient>{r:.3f} {g:.3f} {b:.3f} {a:.3f}</ambient>'
        f'<diffuse>{r:.3f} {g:.3f} {b:.3f} {a:.3f}</diffuse></material>'
        '</visual>'
        '</link>'
        '</model>'
        '</sdf>'
    )


def main() -> int:
    parser = argparse.ArgumentParser(description='Spawn thermal experiment objects.')
    parser.add_argument('--layout', required=True, help='Path to layout_expX.yaml')
    parser.add_argument('--world', default='kitchen', help='Gazebo world name')
    args, _ = parser.parse_known_args()

    objects, _, meta = load_layout(args.layout)
    print(
        f"[spawn_experiment_objects] Waiting for Gazebo world '{args.world}' "
        f"(experiment={meta['experiment_name']}, n={len(objects)})...",
        flush=True,
    )
    if not _wait_for_world_service(args.world, timeout_sec=60.0):
        print(
            f"[spawn_experiment_objects] ERROR: /world/{args.world}/create not available.",
            file=sys.stderr,
            flush=True,
        )
        return 1

    _remove_existing_objects(args.world, [o.obj_id for o in objects])

    for obj in objects:
        sdf_str = _build_sdf(obj)
        cmd = [
            'ros2', 'run', 'ros_gz_sim', 'create',
            '-world', args.world,
            '-name', obj.obj_id,
            f'-x={obj.x:.6f}',
            f'-y={obj.y:.6f}',
            f'-z={obj.z:.6f}',
            '-R=0', '-P=0', '-Y=0',
            '-string', sdf_str,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            print(
                f"[spawn_experiment_objects] ERROR spawning {obj.obj_id}: {res.stderr}",
                file=sys.stderr,
                flush=True,
            )
            return res.returncode
        print(
            f"[spawn_experiment_objects] Spawned {obj.obj_id} ({obj.shape}) "
            f"at ({obj.x:.2f}, {obj.y:.2f}, {obj.z:.3f}) [z_bot={obj.z_min:.3f}]",
            flush=True,
        )

    print('[spawn_experiment_objects] All experiment objects spawned cleanly.', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
