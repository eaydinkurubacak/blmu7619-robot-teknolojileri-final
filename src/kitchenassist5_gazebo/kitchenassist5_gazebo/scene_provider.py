"""Scene and YAML loader for KitchenAssist5 thermal experiments.

Separates geometric layout loading (safe for decision/spawn/monitor nodes)
from ground-truth thermal property loading (restricted to thermal_sensor_node
and thermal_evaluation).
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import yaml


@dataclass(frozen=True)
class GeometryObject:
    """Static primitive object geometry resting on the z=0 ground plane."""
    obj_id: str
    shape: str          # "cylinder" or "box"
    x: float
    y: float
    z: float            # center z (for z=0 ground rest, z == height / 2)
    height: float
    radius: Optional[float] = None
    sx: Optional[float] = None
    sy: Optional[float] = None
    color: Tuple[float, float, float, float] = (0.65, 0.65, 0.68, 1.0)

    @property
    def z_min(self) -> float:
        return self.z - 0.5 * self.height

    @property
    def z_max(self) -> float:
        return self.z + 0.5 * self.height


@dataclass(frozen=True)
class ThermalObject:
    """Geometry combined with physical thermal properties (for sensor/eval only)."""
    geom: GeometryObject
    temperature_c: float
    emissivity: float

    @property
    def obj_id(self) -> str:
        return self.geom.obj_id

    @property
    def temperature_k(self) -> float:
        return self.temperature_c + 273.15


@dataclass(frozen=True)
class ThermalScene:
    """Complete physical thermal scene used internally by thermal_sensor_node."""
    experiment_name: str
    background_temperature_c: float
    objects: List[ThermalObject]

    @property
    def background_temperature_k(self) -> float:
        return self.background_temperature_c + 273.15


def load_layout(layout_path: str) -> Tuple[List[GeometryObject], List[str], Dict]:
    """Load purely geometric object definitions and inspection plan from layout YAML."""
    with open(layout_path, 'r', encoding='utf-8') as f:
        data = yaml.safe_load(f)

    if not isinstance(data, dict) or 'objects' not in data:
        raise ValueError(f"Invalid layout YAML (missing 'objects'): {layout_path}")

    objects: List[GeometryObject] = []
    for entry in data['objects']:
        obj_id = str(entry['id'])
        shape = str(entry['shape']).lower()
        x = float(entry['x'])
        y = float(entry['y'])
        z = float(entry['z'])
        height = float(entry['height'])
        color_raw = entry.get('color', [0.65, 0.65, 0.68, 1.0])
        color = tuple(float(c) for c in color_raw)

        if shape == 'cylinder':
            radius = float(entry['radius'])
            if radius <= 0.0 or height <= 0.0:
                raise ValueError(f"Non-positive cylinder dims for {obj_id}")
            objects.append(GeometryObject(
                obj_id=obj_id, shape=shape, x=x, y=y, z=z,
                height=height, radius=radius, color=color,
            ))
        elif shape == 'box':
            sx = float(entry['sx'])
            sy = float(entry['sy'])
            if sx <= 0.0 or sy <= 0.0 or height <= 0.0:
                raise ValueError(f"Non-positive box dims for {obj_id}")
            objects.append(GeometryObject(
                obj_id=obj_id, shape=shape, x=x, y=y, z=z,
                height=height, sx=sx, sy=sy, color=color,
            ))
        else:
            raise ValueError(f"Unsupported shape '{shape}' for object '{obj_id}'")

    inspection_order = [str(x) for x in data.get('inspection_order', [o.obj_id for o in objects])]
    meta = {
        'experiment_name': str(data.get('experiment_name', 'unknown')),
        'description': str(data.get('description', '')),
    }
    return objects, inspection_order, meta


def load_thermal_world(world_path: str) -> Tuple[float, Dict[str, Dict[str, float]]]:
    """Load ground-truth object temperatures, emissivities, and background temp."""
    with open(world_path, 'r', encoding='utf-8') as f:
        data = yaml.safe_load(f)

    if not isinstance(data, dict) or 'objects' not in data:
        raise ValueError(f"Invalid thermal world YAML (missing 'objects'): {world_path}")

    bg_temp = float(data.get('background_temperature', 25.0))
    thermal_map: Dict[str, Dict[str, float]] = {}
    for obj_id, props in data['objects'].items():
        temp_c = float(props['temperature'])
        eps = float(props['emissivity'])
        if not (0.0 < eps <= 1.0):
            raise ValueError(f"Emissivity out of (0, 1] for {obj_id}: {eps}")
        thermal_map[str(obj_id)] = {'temperature': temp_c, 'emissivity': eps}
    return bg_temp, thermal_map


class SceneProvider:
    """Provides combined geometry + thermal properties for thermal_sensor_node."""

    def __init__(self, scene: ThermalScene):
        self._scene = scene

    @classmethod
    def from_files(cls, layout_path: str, thermal_world_path: str) -> 'SceneProvider':
        geom_objects, _, meta = load_layout(layout_path)
        bg_temp_c, thermal_map = load_thermal_world(thermal_world_path)

        thermal_objects: List[ThermalObject] = []
        for g in geom_objects:
            if g.obj_id not in thermal_map:
                raise KeyError(
                    f"Object '{g.obj_id}' in {layout_path} missing from {thermal_world_path}"
                )
            tp = thermal_map[g.obj_id]
            thermal_objects.append(ThermalObject(
                geom=g,
                temperature_c=tp['temperature'],
                emissivity=tp['emissivity'],
            ))

        scene = ThermalScene(
            experiment_name=meta['experiment_name'],
            background_temperature_c=bg_temp_c,
            objects=thermal_objects,
        )
        return cls(scene)

    @property
    def scene(self) -> ThermalScene:
        return self._scene
