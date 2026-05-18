#!/usr/bin/env python3
"""Path tracer for the image synthesis lab.

The program renders triangular scenes with Lambertian and mirror reflection,
supports emissive area lights, loads OBJ meshes, and saves the result to PPM.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from bisect import bisect_left
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

EPSILON = 1e-4
PI = math.pi


@dataclass(frozen=True)
class Vec3:
    x: float
    y: float
    z: float

    def __add__(self, other: "Vec3") -> "Vec3":
        return Vec3(self.x + other.x, self.y + other.y, self.z + other.z)

    def __sub__(self, other: "Vec3") -> "Vec3":
        return Vec3(self.x - other.x, self.y - other.y, self.z - other.z)

    def __mul__(self, value: float | "Vec3") -> "Vec3":
        if isinstance(value, Vec3):
            return Vec3(self.x * value.x, self.y * value.y, self.z * value.z)
        return Vec3(self.x * value, self.y * value, self.z * value)

    def __rmul__(self, value: float | "Vec3") -> "Vec3":
        return self * value

    def __truediv__(self, value: float | "Vec3") -> "Vec3":
        if isinstance(value, Vec3):
            return Vec3(self.x / value.x, self.y / value.y, self.z / value.z)
        return Vec3(self.x / value, self.y / value, self.z / value)

    def __neg__(self) -> "Vec3":
        return Vec3(-self.x, -self.y, -self.z)

    def dot(self, other: "Vec3") -> float:
        return self.x * other.x + self.y * other.y + self.z * other.z

    def cross(self, other: "Vec3") -> "Vec3":
        return Vec3(
            self.y * other.z - self.z * other.y,
            self.z * other.x - self.x * other.z,
            self.x * other.y - self.y * other.x,
        )

    def length(self) -> float:
        return math.sqrt(self.dot(self))

    def normalized(self) -> "Vec3":
        length = self.length()
        if length == 0:
            raise ValueError("Zero-length vector cannot be normalized")
        return self / length

    def max_component(self) -> float:
        return max(self.x, self.y, self.z)

    def min_component(self) -> float:
        return min(self.x, self.y, self.z)

    def clamp(self, low: float, high: float) -> "Vec3":
        return Vec3(
            min(max(self.x, low), high),
            min(max(self.y, low), high),
            min(max(self.z, low), high),
        )

    def axis(self, axis_index: int) -> float:
        if axis_index == 0:
            return self.x
        if axis_index == 1:
            return self.y
        return self.z


BLACK = Vec3(0.0, 0.0, 0.0)
WHITE = Vec3(1.0, 1.0, 1.0)


def vec3_from_json(value: Sequence[float]) -> Vec3:
    if len(value) != 3:
        raise ValueError(f"Expected 3 numbers, got {value!r}")
    return Vec3(float(value[0]), float(value[1]), float(value[2]))


def luminance(color: Vec3) -> float:
    return 0.2126 * color.x + 0.7152 * color.y + 0.0722 * color.z


def reflect(direction: Vec3, normal: Vec3) -> Vec3:
    return (direction - normal * (2.0 * direction.dot(normal))).normalized()


def build_tangent_frame(normal: Vec3) -> Tuple[Vec3, Vec3]:
    helper = Vec3(0.0, 1.0, 0.0) if abs(normal.y) < 0.99 else Vec3(1.0, 0.0, 0.0)
    tangent = helper.cross(normal).normalized()
    bitangent = normal.cross(tangent)
    return tangent, bitangent


def cosine_sample_hemisphere(normal: Vec3, rng: random.Random) -> Vec3:
    r1 = rng.random()
    r2 = rng.random()
    phi = 2.0 * PI * r1
    radius = math.sqrt(r2)
    x = math.cos(phi) * radius
    y = math.sin(phi) * radius
    z = math.sqrt(max(0.0, 1.0 - r2))
    tangent, bitangent = build_tangent_frame(normal)
    return (tangent * x + bitangent * y + normal * z).normalized()


@dataclass(frozen=True)
class Ray:
    origin: Vec3
    direction: Vec3


@dataclass(frozen=True)
class Material:
    name: str
    diffuse: Vec3
    mirror: Vec3
    emission: Vec3

    def validate(self) -> None:
        total = self.diffuse + self.mirror
        if total.max_component() > 1.0 + 1e-9:
            raise ValueError(
                f"Material '{self.name}' violates energy conservation: "
                f"diffuse + mirror must be <= 1 per channel"
            )

    @property
    def is_light(self) -> bool:
        return self.emission.max_component() > 0.0


@dataclass(frozen=True)
class AABB:
    minimum: Vec3
    maximum: Vec3

    @staticmethod
    def from_points(points: Iterable[Vec3]) -> "AABB":
        points = list(points)
        min_x = min(point.x for point in points)
        min_y = min(point.y for point in points)
        min_z = min(point.z for point in points)
        max_x = max(point.x for point in points)
        max_y = max(point.y for point in points)
        max_z = max(point.z for point in points)
        return AABB(Vec3(min_x, min_y, min_z), Vec3(max_x, max_y, max_z))

    def union(self, other: "AABB") -> "AABB":
        return AABB(
            Vec3(
                min(self.minimum.x, other.minimum.x),
                min(self.minimum.y, other.minimum.y),
                min(self.minimum.z, other.minimum.z),
            ),
            Vec3(
                max(self.maximum.x, other.maximum.x),
                max(self.maximum.y, other.maximum.y),
                max(self.maximum.z, other.maximum.z),
            ),
        )

    def centroid(self) -> Vec3:
        return (self.minimum + self.maximum) * 0.5

    def intersect(self, ray: Ray, t_min: float, t_max: float) -> bool:
        for axis in range(3):
            origin = ray.origin.axis(axis)
            direction = ray.direction.axis(axis)
            low = self.minimum.axis(axis)
            high = self.maximum.axis(axis)

            if abs(direction) < 1e-12:
                if origin < low or origin > high:
                    return False
                continue

            inv_direction = 1.0 / direction
            t0 = (low - origin) * inv_direction
            t1 = (high - origin) * inv_direction
            if t0 > t1:
                t0, t1 = t1, t0
            t_min = max(t_min, t0)
            t_max = min(t_max, t1)
            if t_max <= t_min:
                return False
        return True


@dataclass(frozen=True)
class Triangle:
    v0: Vec3
    v1: Vec3
    v2: Vec3
    material_index: int
    geometric_normal: Vec3
    area: float
    centroid: Vec3
    bbox: AABB

    @staticmethod
    def from_vertices(v0: Vec3, v1: Vec3, v2: Vec3, material_index: int) -> "Triangle":
        cross = (v1 - v0).cross(v2 - v0)
        area = cross.length() * 0.5
        if area <= 0.0:
            raise ValueError("Degenerate triangle detected")
        normal = cross.normalized()
        centroid = (v0 + v1 + v2) / 3.0
        bbox = AABB.from_points([v0, v1, v2])
        return Triangle(v0, v1, v2, material_index, normal, area, centroid, bbox)


@dataclass(frozen=True)
class HitRecord:
    t: float
    position: Vec3
    geometric_normal: Vec3
    shading_normal: Vec3
    triangle: Triangle
    material: Material


@dataclass
class BVHNode:
    bbox: AABB
    left: Optional["BVHNode"] = None
    right: Optional["BVHNode"] = None
    triangles: Optional[List[Triangle]] = None

    @property
    def is_leaf(self) -> bool:
        return self.triangles is not None


@dataclass(frozen=True)
class Camera:
    eye: Vec3
    look_at: Vec3
    up: Vec3
    fov_degrees: float
    width: int
    height: int

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError("Image resolution must be positive")

    def generate_ray(self, pixel_x: float, pixel_y: float) -> Ray:
        aspect = self.width / self.height
        theta = math.radians(self.fov_degrees)
        half_height = math.tan(theta * 0.5)
        half_width = aspect * half_height

        forward = (self.look_at - self.eye).normalized()
        right = forward.cross(self.up).normalized()
        true_up = right.cross(forward).normalized()

        screen_x = ((pixel_x / self.width) * 2.0 - 1.0) * half_width
        screen_y = (1.0 - (pixel_y / self.height) * 2.0) * half_height
        direction = (forward + right * screen_x + true_up * screen_y).normalized()
        return Ray(self.eye, direction)


@dataclass(frozen=True)
class RenderSettings:
    width: int
    height: int
    samples_per_pixel: int
    max_depth: int
    russian_roulette_depth: int
    background: Vec3


@dataclass(frozen=True)
class PostProcessSettings:
    normalization: str
    gamma: float
    exposure: float
    fixed_scale: float


class Scene:
    def __init__(self, materials: List[Material], triangles: List[Triangle]) -> None:
        if not triangles:
            raise ValueError("Scene must contain at least one triangle")
        self.materials = materials
        self.triangles = triangles
        self.bvh = build_bvh(triangles)
        self.light_triangles: List[Triangle] = []
        self.light_cdf: List[float] = []
        total_power = 0.0

        for triangle in triangles:
            material = materials[triangle.material_index]
            if not material.is_light:
                continue
            power = max(1e-12, triangle.area * luminance(material.emission))
            total_power += power
            self.light_triangles.append(triangle)
            self.light_cdf.append(total_power)

        self.total_light_power = total_power

    def intersect(self, ray: Ray, t_min: float = EPSILON, t_max: float = float("inf")) -> Optional[HitRecord]:
        return intersect_bvh(self.bvh, self.materials, ray, t_min, t_max)

    def is_occluded(self, ray: Ray, max_distance: float) -> bool:
        hit = self.intersect(ray, EPSILON, max_distance - EPSILON)
        return hit is not None

    def sample_light(self, rng: random.Random) -> Tuple[Triangle, Vec3, float]:
        if not self.light_triangles:
            raise ValueError("Scene contains no emissive triangles")
        threshold = rng.random() * self.total_light_power
        index = bisect_left(self.light_cdf, threshold)
        index = min(index, len(self.light_triangles) - 1)
        triangle = self.light_triangles[index]
        previous = 0.0 if index == 0 else self.light_cdf[index - 1]
        triangle_probability = (self.light_cdf[index] - previous) / self.total_light_power

        sqrt_r1 = math.sqrt(rng.random())
        r2 = rng.random()
        bary0 = 1.0 - sqrt_r1
        bary1 = sqrt_r1 * (1.0 - r2)
        bary2 = sqrt_r1 * r2
        point = triangle.v0 * bary0 + triangle.v1 * bary1 + triangle.v2 * bary2
        pdf_area = triangle_probability / triangle.area
        return triangle, point, pdf_area


def build_bvh(triangles: List[Triangle], leaf_size: int = 4) -> BVHNode:
    if len(triangles) <= leaf_size:
        bbox = triangles[0].bbox
        for triangle in triangles[1:]:
            bbox = bbox.union(triangle.bbox)
        return BVHNode(bbox=bbox, triangles=list(triangles))

    centroid_bbox = AABB.from_points([triangle.centroid for triangle in triangles])
    extent = centroid_bbox.maximum - centroid_bbox.minimum
    axis = 0
    if extent.y > extent.x and extent.y >= extent.z:
        axis = 1
    elif extent.z > extent.x and extent.z >= extent.y:
        axis = 2

    sorted_triangles = sorted(triangles, key=lambda triangle: triangle.centroid.axis(axis))
    midpoint = len(sorted_triangles) // 2
    left = build_bvh(sorted_triangles[:midpoint], leaf_size)
    right = build_bvh(sorted_triangles[midpoint:], leaf_size)
    return BVHNode(bbox=left.bbox.union(right.bbox), left=left, right=right)


def intersect_triangle(ray: Ray, triangle: Triangle, materials: List[Material], t_min: float, t_max: float) -> Optional[HitRecord]:
    edge1 = triangle.v1 - triangle.v0
    edge2 = triangle.v2 - triangle.v0
    pvec = ray.direction.cross(edge2)
    det = edge1.dot(pvec)
    if abs(det) < 1e-12:
        return None

    inv_det = 1.0 / det
    tvec = ray.origin - triangle.v0
    u = tvec.dot(pvec) * inv_det
    if u < 0.0 or u > 1.0:
        return None

    qvec = tvec.cross(edge1)
    v = ray.direction.dot(qvec) * inv_det
    if v < 0.0 or u + v > 1.0:
        return None

    t = edge2.dot(qvec) * inv_det
    if t < t_min or t > t_max:
        return None

    position = ray.origin + ray.direction * t
    geometric_normal = triangle.geometric_normal
    shading_normal = geometric_normal if geometric_normal.dot(ray.direction) < 0.0 else -geometric_normal
    material = materials[triangle.material_index]
    return HitRecord(t, position, geometric_normal, shading_normal, triangle, material)


def intersect_bvh(node: BVHNode, materials: List[Material], ray: Ray, t_min: float, t_max: float) -> Optional[HitRecord]:
    if not node.bbox.intersect(ray, t_min, t_max):
        return None

    if node.is_leaf:
        best_hit: Optional[HitRecord] = None
        closest = t_max
        assert node.triangles is not None
        for triangle in node.triangles:
            hit = intersect_triangle(ray, triangle, materials, t_min, closest)
            if hit is not None and hit.t < closest:
                closest = hit.t
                best_hit = hit
        return best_hit

    best_hit: Optional[HitRecord] = None
    if node.left is not None:
        best_hit = intersect_bvh(node.left, materials, ray, t_min, t_max)
        if best_hit is not None:
            t_max = best_hit.t
    if node.right is not None:
        right_hit = intersect_bvh(node.right, materials, ray, t_min, t_max)
        if right_hit is not None and (best_hit is None or right_hit.t < best_hit.t):
            best_hit = right_hit
    return best_hit


def estimate_direct_light(scene: Scene, hit: HitRecord, rng: random.Random) -> Vec3:
    if not scene.light_triangles or hit.material.diffuse.max_component() <= 0.0:
        return BLACK

    light_triangle, light_point, pdf_area = scene.sample_light(rng)
    to_light = light_point - hit.position
    distance_sq = to_light.dot(to_light)
    if distance_sq <= EPSILON:
        return BLACK

    distance = math.sqrt(distance_sq)
    wi = to_light / distance
    cos_surface = hit.shading_normal.dot(wi)
    if cos_surface <= 0.0:
        return BLACK

    light_normal = light_triangle.geometric_normal
    cos_light = light_normal.dot(-wi)
    if cos_light <= 0.0:
        return BLACK

    shadow_origin = hit.position + hit.shading_normal * EPSILON
    shadow_ray = Ray(shadow_origin, wi)
    if scene.is_occluded(shadow_ray, distance):
        return BLACK

    light_material = scene.materials[light_triangle.material_index]
    geometry = (cos_surface * cos_light) / distance_sq
    bsdf = hit.material.diffuse / PI
    return bsdf * light_material.emission * (geometry / pdf_area)


def trace_ray(scene: Scene, ray: Ray, settings: RenderSettings, rng: random.Random) -> Vec3:
    radiance = BLACK
    throughput = WHITE
    specular_bounce = True

    for depth in range(settings.max_depth):
        hit = scene.intersect(ray)
        if hit is None:
            radiance += throughput * settings.background
            break

        material = hit.material
        if material.is_light and specular_bounce:
            radiance += throughput * material.emission

        radiance += throughput * estimate_direct_light(scene, hit, rng)

        diffuse_strength = max(0.0, luminance(material.diffuse))
        mirror_strength = max(0.0, luminance(material.mirror))
        total_strength = diffuse_strength + mirror_strength
        if total_strength <= 0.0:
            break

        diffuse_probability = diffuse_strength / total_strength if diffuse_strength > 0.0 else 0.0
        choose_diffuse = diffuse_probability > 0.0 and rng.random() < diffuse_probability

        if choose_diffuse:
            new_direction = cosine_sample_hemisphere(hit.shading_normal, rng)
            throughput = throughput * (material.diffuse / diffuse_probability)
            specular_bounce = False
        else:
            mirror_probability = 1.0 - diffuse_probability
            if mirror_probability <= 0.0:
                break
            new_direction = reflect(ray.direction, hit.shading_normal)
            throughput = throughput * (material.mirror / mirror_probability)
            specular_bounce = True

        if throughput.max_component() <= 0.0:
            break

        if depth >= settings.russian_roulette_depth:
            survival_probability = min(0.95, max(0.05, throughput.max_component()))
            if rng.random() > survival_probability:
                break
            throughput = throughput / survival_probability

        ray = Ray(hit.position + hit.shading_normal * EPSILON, new_direction)

    return radiance


def render(scene: Scene, camera: Camera, settings: RenderSettings, seed: int) -> List[List[Vec3]]:
    image: List[List[Vec3]] = [[BLACK for _ in range(settings.width)] for _ in range(settings.height)]
    base_rng = random.Random(seed)
    start = time.time()

    for y in range(settings.height):
        row_seed = base_rng.randrange(1 << 30)
        rng = random.Random(row_seed)
        for x in range(settings.width):
            color = BLACK
            for _ in range(settings.samples_per_pixel):
                pixel_x = x + rng.random()
                pixel_y = y + rng.random()
                ray = camera.generate_ray(pixel_x, pixel_y)
                color += trace_ray(scene, ray, settings, rng)
            image[y][x] = color / settings.samples_per_pixel

        elapsed = time.time() - start
        progress = (y + 1) / settings.height
        eta = elapsed / progress - elapsed if progress > 0 else 0.0
        print(
            f"\rRendered {y + 1}/{settings.height} rows "
            f"({progress * 100:5.1f}%), elapsed {elapsed:6.1f}s, ETA {eta:6.1f}s",
            end="",
            file=sys.stderr,
            flush=True,
        )

    print(file=sys.stderr)
    return image


def normalization_scale(image: List[List[Vec3]], postprocess: PostProcessSettings) -> float:
    if postprocess.normalization == "fixed":
        return postprocess.fixed_scale

    flat_pixels = [pixel for row in image for pixel in row]
    if not flat_pixels:
        return 1.0

    if postprocess.normalization == "max":
        peak = max(pixel.max_component() for pixel in flat_pixels)
        return 1.0 / peak if peak > 0.0 else 1.0

    if postprocess.normalization == "mean0.5":
        mean_luminance = sum(luminance(pixel) for pixel in flat_pixels) / len(flat_pixels)
        return 0.5 / mean_luminance if mean_luminance > 0.0 else 1.0

    raise ValueError(f"Unsupported normalization mode: {postprocess.normalization}")


def write_ppm(path: Path, image: List[List[Vec3]], postprocess: PostProcessSettings) -> None:
    scale = normalization_scale(image, postprocess) * postprocess.exposure
    width = len(image[0]) if image else 0
    height = len(image)

    with path.open("wb") as output:
        output.write(f"P6\n{width} {height}\n255\n".encode("ascii"))
        for row in image:
            for pixel in row:
                mapped = (pixel * scale).clamp(0.0, 1.0)
                gamma_corrected = Vec3(
                    mapped.x ** (1.0 / postprocess.gamma),
                    mapped.y ** (1.0 / postprocess.gamma),
                    mapped.z ** (1.0 / postprocess.gamma),
                )
                output.write(
                    bytes(
                        [
                            int(gamma_corrected.x * 255.0 + 0.5),
                            int(gamma_corrected.y * 255.0 + 0.5),
                            int(gamma_corrected.z * 255.0 + 0.5),
                        ]
                    )
                )


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as source:
        return json.load(source)


def parse_scale(value: float | Sequence[float]) -> Vec3:
    if isinstance(value, (int, float)):
        scale = float(value)
        return Vec3(scale, scale, scale)
    return vec3_from_json(value)


def rotate_vector(vector: Vec3, rotation_degrees: Vec3) -> Vec3:
    x_angle = math.radians(rotation_degrees.x)
    y_angle = math.radians(rotation_degrees.y)
    z_angle = math.radians(rotation_degrees.z)

    x, y, z = vector.x, vector.y, vector.z

    cos_x, sin_x = math.cos(x_angle), math.sin(x_angle)
    y, z = y * cos_x - z * sin_x, y * sin_x + z * cos_x

    cos_y, sin_y = math.cos(y_angle), math.sin(y_angle)
    x, z = x * cos_y + z * sin_y, -x * sin_y + z * cos_y

    cos_z, sin_z = math.cos(z_angle), math.sin(z_angle)
    x, y = x * cos_z - y * sin_z, x * sin_z + y * cos_z

    return Vec3(x, y, z)


def transform_vertex(vertex: Vec3, scale: Vec3, rotation: Vec3, translation: Vec3) -> Vec3:
    scaled = vertex * scale
    rotated = rotate_vector(scaled, rotation)
    return rotated + translation


def triangulate_quad(points: Sequence[Vec3], material_index: int) -> List[Triangle]:
    if len(points) != 4:
        raise ValueError("Quad requires exactly four points")
    return [
        Triangle.from_vertices(points[0], points[1], points[2], material_index),
        Triangle.from_vertices(points[0], points[2], points[3], material_index),
    ]


def build_box(minimum: Vec3, maximum: Vec3, material_index: int) -> List[Triangle]:
    x0, y0, z0 = minimum.x, minimum.y, minimum.z
    x1, y1, z1 = maximum.x, maximum.y, maximum.z

    p000 = Vec3(x0, y0, z0)
    p001 = Vec3(x0, y0, z1)
    p010 = Vec3(x0, y1, z0)
    p011 = Vec3(x0, y1, z1)
    p100 = Vec3(x1, y0, z0)
    p101 = Vec3(x1, y0, z1)
    p110 = Vec3(x1, y1, z0)
    p111 = Vec3(x1, y1, z1)

    triangles: List[Triangle] = []
    faces = [
        [p001, p101, p111, p011],
        [p100, p000, p010, p110],
        [p000, p001, p011, p010],
        [p101, p100, p110, p111],
        [p010, p011, p111, p110],
        [p000, p100, p101, p001],
    ]
    for face in faces:
        triangles.extend(triangulate_quad(face, material_index))
    return triangles


def load_obj_triangles(
    obj_path: Path,
    material_index: int,
    scene_path: Path,
    scale: Vec3,
    rotation: Vec3,
    translation: Vec3,
) -> List[Triangle]:
    vertices: List[Vec3] = []
    triangles: List[Triangle] = []

    resolved_obj = obj_path if obj_path.is_absolute() else scene_path.parent / obj_path
    with resolved_obj.open("r", encoding="utf-8") as source:
        for line in source:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue

            parts = stripped.split()
            if parts[0] == "v":
                vertex = vec3_from_json([float(parts[1]), float(parts[2]), float(parts[3])])
                vertices.append(transform_vertex(vertex, scale, rotation, translation))
            elif parts[0] == "f":
                face_indices: List[int] = []
                for token in parts[1:]:
                    raw_index = token.split("/")[0]
                    index = int(raw_index)
                    if index < 0:
                        index = len(vertices) + index + 1
                    face_indices.append(index - 1)

                if len(face_indices) < 3:
                    continue
                origin = vertices[face_indices[0]]
                for i in range(1, len(face_indices) - 1):
                    v1 = vertices[face_indices[i]]
                    v2 = vertices[face_indices[i + 1]]
                    triangles.append(Triangle.from_vertices(origin, v1, v2, material_index))

    return triangles


def load_scene(scene_path: Path, overrides: argparse.Namespace) -> Tuple[Scene, Camera, RenderSettings, PostProcessSettings]:
    data = read_json(scene_path)

    material_names = list(data["materials"].keys())
    materials: List[Material] = []
    material_indices: dict[str, int] = {}
    for index, name in enumerate(material_names):
        material_data = data["materials"][name]
        material = Material(
            name=name,
            diffuse=vec3_from_json(material_data.get("diffuse", [0.0, 0.0, 0.0])),
            mirror=vec3_from_json(material_data.get("mirror", [0.0, 0.0, 0.0])),
            emission=vec3_from_json(material_data.get("emission", [0.0, 0.0, 0.0])),
        )
        material.validate()
        materials.append(material)
        material_indices[name] = index

    triangles: List[Triangle] = []
    for obj in data["objects"]:
        material_name = obj["material"]
        if material_name not in material_indices:
            raise ValueError(f"Unknown material '{material_name}'")
        material_index = material_indices[material_name]
        obj_type = obj["type"]

        if obj_type == "triangle":
            points = [vec3_from_json(point) for point in obj["points"]]
            triangles.append(Triangle.from_vertices(points[0], points[1], points[2], material_index))
        elif obj_type == "quad":
            points = [vec3_from_json(point) for point in obj["points"]]
            triangles.extend(triangulate_quad(points, material_index))
        elif obj_type == "box":
            triangles.extend(
                build_box(
                    vec3_from_json(obj["min"]),
                    vec3_from_json(obj["max"]),
                    material_index,
                )
            )
        elif obj_type == "obj":
            scale = parse_scale(obj.get("scale", 1.0))
            rotation = vec3_from_json(obj.get("rotate", [0.0, 0.0, 0.0]))
            translation = vec3_from_json(obj.get("translate", [0.0, 0.0, 0.0]))
            triangles.extend(
                load_obj_triangles(
                    Path(obj["path"]),
                    material_index,
                    scene_path,
                    scale,
                    rotation,
                    translation,
                )
            )
        else:
            raise ValueError(f"Unsupported object type: {obj_type}")

    camera_data = data["camera"]
    render_data = data["render"]
    post_data = data.get("postprocess", {})

    width = overrides.width or int(render_data["width"])
    height = overrides.height or int(render_data["height"])
    samples_per_pixel = overrides.spp or int(render_data["samples_per_pixel"])
    max_depth = overrides.max_depth or int(render_data.get("max_depth", 8))
    rr_depth = overrides.rr_depth or int(render_data.get("russian_roulette_depth", 3))

    camera = Camera(
        eye=vec3_from_json(camera_data["eye"]),
        look_at=vec3_from_json(camera_data["look_at"]),
        up=vec3_from_json(camera_data.get("up", [0.0, 1.0, 0.0])),
        fov_degrees=float(camera_data["fov_degrees"]),
        width=width,
        height=height,
    )
    settings = RenderSettings(
        width=width,
        height=height,
        samples_per_pixel=samples_per_pixel,
        max_depth=max_depth,
        russian_roulette_depth=rr_depth,
        background=vec3_from_json(render_data.get("background", [0.0, 0.0, 0.0])),
    )
    postprocess = PostProcessSettings(
        normalization=post_data.get("normalization", "max"),
        gamma=float(post_data.get("gamma", 2.2)),
        exposure=float(post_data.get("exposure", 1.0)),
        fixed_scale=float(post_data.get("fixed_scale", 1.0)),
    )
    return Scene(materials, triangles), camera, settings, postprocess


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Path tracer for triangular scenes with diffuse and mirror materials."
    )
    parser.add_argument(
        "--scene",
        type=Path,
        default=Path("scene_cornell.json"),
        help="Path to the JSON scene description.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("render.ppm"),
        help="Path to the output PPM image.",
    )
    parser.add_argument("--width", type=int, help="Override image width from the scene file.")
    parser.add_argument("--height", type=int, help="Override image height from the scene file.")
    parser.add_argument("--spp", type=int, help="Override samples per pixel from the scene file.")
    parser.add_argument("--max-depth", type=int, help="Override maximum path depth.")
    parser.add_argument("--rr-depth", type=int, help="Override Russian roulette start depth.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible renders.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    scene_path = args.scene.resolve()
    output_path = args.output.resolve()

    scene, camera, settings, postprocess = load_scene(scene_path, args)
    print(
        "Rendering scene "
        f"{scene_path.name}: {settings.width}x{settings.height}, "
        f"{settings.samples_per_pixel} spp, max depth {settings.max_depth}",
        file=sys.stderr,
    )
    image = render(scene, camera, settings, args.seed)
    write_ppm(output_path, image, postprocess)
    print(f"Saved image to {output_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
