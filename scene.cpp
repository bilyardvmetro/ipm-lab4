#include "scene.h"

#include <algorithm>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <utility>

Scene::Scene(std::vector<Material> materials, std::vector<Triangle> triangles)
    : materials_(std::move(materials)),
      triangles_(std::move(triangles)) {
    if (triangles_.empty()) {
        throw std::runtime_error("Scene must contain at least one triangle");
    }
    build_bvh();
    build_lights();
}

const Material& Scene::material(int index) const {
    return materials_.at(index);
}

const Triangle& Scene::triangle(int index) const {
    return triangles_.at(index);
}

std::optional<HitRecord> Scene::intersect(const Ray& ray, double t_min, double t_max) const {
    std::optional<HitRecord> best_hit;
    intersect_bvh(0, ray, t_min, t_max, best_hit);
    return best_hit;
}

bool Scene::is_occluded(const Ray& ray, double max_distance) const {
    return intersect(ray, kEpsilon, max_distance - kEpsilon).has_value();
}

void Scene::build_lights() {
    for (std::size_t i = 0; i < triangles_.size(); ++i) {
        const Triangle& tri = triangles_[i];
        const Material& mat = materials_[tri.material_index];
        if (!mat.is_light()) {
            continue;
        }
        const double power = std::max(1e-12, tri.area * luminance(mat.emission));
        total_light_power_ += power;
        light_triangle_indices_.push_back(static_cast<int>(i));
        light_cdf_.push_back(total_light_power_);
    }
}

void Scene::build_bvh() {
    triangle_indices_.resize(triangles_.size());
    for (std::size_t i = 0; i < triangles_.size(); ++i) {
        triangle_indices_[i] = static_cast<int>(i);
    }
    bvh_nodes_.reserve(triangles_.size() * 2);
    build_bvh_node(0, static_cast<int>(triangle_indices_.size()));
}

int Scene::build_bvh_node(int begin, int end) {
    BvhNode node;
    node.bbox = triangles_.at(triangle_indices_.at(begin)).bbox;
    AABB centroid_bbox = {
        triangles_.at(triangle_indices_.at(begin)).centroid,
        triangles_.at(triangle_indices_.at(begin)).centroid,
    };

    for (int i = begin + 1; i < end; ++i) {
        const Triangle& tri = triangles_.at(triangle_indices_.at(i));
        node.bbox = node.bbox.united(tri.bbox);
        centroid_bbox = centroid_bbox.united({tri.centroid, tri.centroid});
    }

    const int count = end - begin;
    constexpr int kLeafSize = 4;
    if (count <= kLeafSize) {
        node.start = begin;
        node.count = count;
        bvh_nodes_.push_back(node);
        return static_cast<int>(bvh_nodes_.size() - 1);
    }

    const Vec3 extent = centroid_bbox.maximum - centroid_bbox.minimum;
    int axis = 0;
    if (extent.y > extent.x && extent.y >= extent.z) {
        axis = 1;
    } else if (extent.z > extent.x && extent.z >= extent.y) {
        axis = 2;
    }

    const int mid = begin + count / 2;
    std::nth_element(
        triangle_indices_.begin() + begin,
        triangle_indices_.begin() + mid,
        triangle_indices_.begin() + end,
        [&](int left_index, int right_index) {
            return triangles_[left_index].centroid.axis(axis) < triangles_[right_index].centroid.axis(axis);
        }
    );

    const int node_index = static_cast<int>(bvh_nodes_.size());
    bvh_nodes_.push_back(node);
    const int left = build_bvh_node(begin, mid);
    const int right = build_bvh_node(mid, end);
    bvh_nodes_[node_index].left = left;
    bvh_nodes_[node_index].right = right;
    return node_index;
}

std::optional<HitRecord> Scene::intersect_triangle(const Ray& ray, int triangle_index, double t_min, double t_max) const {
    const Triangle& tri = triangles_.at(triangle_index);
    const Vec3 edge1 = tri.v1 - tri.v0;
    const Vec3 edge2 = tri.v2 - tri.v0;
    const Vec3 pvec = ray.direction.cross(edge2);
    const double det = edge1.dot(pvec);

    if (std::abs(det) < 1e-12) {
        return std::nullopt;
    }

    const double inverse_det = 1.0 / det;
    const Vec3 tvec = ray.origin - tri.v0;
    const double u = tvec.dot(pvec) * inverse_det;
    if (u < 0.0 || u > 1.0) {
        return std::nullopt;
    }

    const Vec3 qvec = tvec.cross(edge1);
    const double v = ray.direction.dot(qvec) * inverse_det;
    if (v < 0.0 || u + v > 1.0) {
        return std::nullopt;
    }

    const double t = edge2.dot(qvec) * inverse_det;
    if (t < t_min || t > t_max) {
        return std::nullopt;
    }

    const Vec3 position = ray.origin + ray.direction * t;
    const Vec3 geometric_normal = tri.geometric_normal;
    const Vec3 shading_normal = geometric_normal.dot(ray.direction) < 0.0 ? geometric_normal : -geometric_normal;
    return HitRecord{t, position, geometric_normal, shading_normal, triangle_index, tri.material_index, tri.object_index};
}

void Scene::intersect_bvh(
    int node_index,
    const Ray& ray,
    double t_min,
    double t_max,
    std::optional<HitRecord>& best_hit
) const {
    double node_near = t_min;
    if (!bvh_nodes_[node_index].bbox.intersect(ray, t_min, t_max, &node_near)) {
        return;
    }

    const BvhNode& node = bvh_nodes_[node_index];
    if (node.is_leaf()) {
        double closest = best_hit.has_value() ? best_hit->t : t_max;
        for (int i = 0; i < node.count; ++i) {
            const int triangle_index = triangle_indices_[node.start + i];
            std::optional<HitRecord> hit = intersect_triangle(ray, triangle_index, t_min, closest);
            if (hit.has_value() && hit->t < closest) {
                closest = hit->t;
                best_hit = hit;
            }
        }
        return;
    }

    const int left = node.left;
    const int right = node.right;
    double left_near = t_min;
    double right_near = t_min;
    const bool hit_left = left >= 0 && bvh_nodes_[left].bbox.intersect(ray, t_min, t_max, &left_near);
    const bool hit_right = right >= 0 && bvh_nodes_[right].bbox.intersect(ray, t_min, t_max, &right_near);

    if (hit_left && hit_right) {
        if (left_near <= right_near) {
            intersect_bvh(left, ray, t_min, t_max, best_hit);
            if (best_hit.has_value()) {
                t_max = best_hit->t;
            }
            intersect_bvh(right, ray, t_min, t_max, best_hit);
        } else {
            intersect_bvh(right, ray, t_min, t_max, best_hit);
            if (best_hit.has_value()) {
                t_max = best_hit->t;
            }
            intersect_bvh(left, ray, t_min, t_max, best_hit);
        }
    } else if (hit_left) {
        intersect_bvh(left, ray, t_min, t_max, best_hit);
    } else if (hit_right) {
        intersect_bvh(right, ray, t_min, t_max, best_hit);
    }
}
