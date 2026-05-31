#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

constexpr double kEpsilon = 1e-4;
constexpr double kPi = 3.14159265358979323846;

struct Vec3 {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;

    Vec3() = default;
    Vec3(double x_value, double y_value, double z_value) : x(x_value), y(y_value), z(z_value) {}

    Vec3 operator+(const Vec3& other) const { return {x + other.x, y + other.y, z + other.z}; }
    Vec3 operator-(const Vec3& other) const { return {x - other.x, y - other.y, z - other.z}; }
    Vec3 operator-() const { return {-x, -y, -z}; }
    Vec3 operator*(double value) const { return {x * value, y * value, z * value}; }
    Vec3 operator*(const Vec3& other) const { return {x * other.x, y * other.y, z * other.z}; }
    Vec3 operator/(double value) const { return {x / value, y / value, z / value}; }
    Vec3 operator/(const Vec3& other) const { return {x / other.x, y / other.y, z / other.z}; }

    Vec3& operator+=(const Vec3& other) {
        x += other.x;
        y += other.y;
        z += other.z;
        return *this;
    }

    double dot(const Vec3& other) const { return x * other.x + y * other.y + z * other.z; }

    Vec3 cross(const Vec3& other) const {
        return {
            y * other.z - z * other.y,
            z * other.x - x * other.z,
            x * other.y - y * other.x,
        };
    }

    double length() const { return std::sqrt(dot(*this)); }

    Vec3 normalized() const {
        const double len = length();
        if (len <= 0.0) {
            throw std::runtime_error("Cannot normalize a zero-length vector");
        }
        return *this / len;
    }

    double max_component() const { return std::max({x, y, z}); }
    double min_component() const { return std::min({x, y, z}); }

    Vec3 clamp(double low, double high) const {
        return {
            std::clamp(x, low, high),
            std::clamp(y, low, high),
            std::clamp(z, low, high),
        };
    }

    double axis(int axis_index) const {
        if (axis_index == 0) {
            return x;
        }
        if (axis_index == 1) {
            return y;
        }
        return z;
    }
};

inline Vec3 operator*(double value, const Vec3& vector) {
    return vector * value;
}

inline const Vec3 kBlack{0.0, 0.0, 0.0};
inline const Vec3 kWhite{1.0, 1.0, 1.0};

inline double luminance(const Vec3& color) {
    return 0.2126 * color.x + 0.7152 * color.y + 0.0722 * color.z;
}

inline Vec3 reflect(const Vec3& direction, const Vec3& normal) {
    return (direction - normal * (2.0 * direction.dot(normal))).normalized();
}

inline std::pair<Vec3, Vec3> build_tangent_frame(const Vec3& normal) {
    const Vec3 helper = std::abs(normal.y) < 0.99 ? Vec3{0.0, 1.0, 0.0} : Vec3{1.0, 0.0, 0.0};
    const Vec3 tangent = helper.cross(normal).normalized();
    const Vec3 bitangent = normal.cross(tangent);
    return {tangent, bitangent};
}

template <typename Rng>
double random_double(Rng& rng) {
    static thread_local std::uniform_real_distribution<double> distribution(0.0, 1.0);
    return distribution(rng);
}

template <typename Rng>
Vec3 cosine_sample_hemisphere(const Vec3& normal, Rng& rng) {
    const double r1 = random_double(rng);
    const double r2 = random_double(rng);
    const double phi = 2.0 * kPi * r1;
    const double radius = std::sqrt(r2);
    const double x = std::cos(phi) * radius;
    const double y = std::sin(phi) * radius;
    const double z = std::sqrt(std::max(0.0, 1.0 - r2));
    const auto [tangent, bitangent] = build_tangent_frame(normal);
    return (tangent * x + bitangent * y + normal * z).normalized();
}

struct Ray {
    Vec3 origin;
    Vec3 direction;
};

struct Material {
    std::string name;
    Vec3 diffuse;
    Vec3 mirror;
    Vec3 emission;

    void validate() const {
        const Vec3 total = diffuse + mirror;
        if (total.max_component() > 1.0 + 1e-9) {
            throw std::runtime_error(
                "Material '" + name + "' violates energy conservation: diffuse + mirror must be <= 1"
            );
        }
    }

    bool is_light() const {
        return emission.max_component() > 0.0;
    }
};

struct AABB {
    Vec3 minimum;
    Vec3 maximum;

    static AABB from_points(const std::vector<Vec3>& points) {
        if (points.empty()) {
            throw std::runtime_error("AABB requires at least one point");
        }
        Vec3 min_value = points.front();
        Vec3 max_value = points.front();
        for (const Vec3& point : points) {
            min_value.x = std::min(min_value.x, point.x);
            min_value.y = std::min(min_value.y, point.y);
            min_value.z = std::min(min_value.z, point.z);
            max_value.x = std::max(max_value.x, point.x);
            max_value.y = std::max(max_value.y, point.y);
            max_value.z = std::max(max_value.z, point.z);
        }
        return {min_value, max_value};
    }

    AABB united(const AABB& other) const {
        return {
            {
                std::min(minimum.x, other.minimum.x),
                std::min(minimum.y, other.minimum.y),
                std::min(minimum.z, other.minimum.z),
            },
            {
                std::max(maximum.x, other.maximum.x),
                std::max(maximum.y, other.maximum.y),
                std::max(maximum.z, other.maximum.z),
            },
        };
    }

    Vec3 centroid() const {
        return (minimum + maximum) * 0.5;
    }

    bool intersect(const Ray& ray, double t_min, double t_max, double* hit_near = nullptr) const {
        double local_near = t_min;
        for (int axis = 0; axis < 3; ++axis) {
            const double origin = ray.origin.axis(axis);
            const double direction = ray.direction.axis(axis);
            const double low = minimum.axis(axis);
            const double high = maximum.axis(axis);

            if (std::abs(direction) < 1e-12) {
                if (origin < low || origin > high) {
                    return false;
                }
                continue;
            }

            const double inverse_direction = 1.0 / direction;
            double t0 = (low - origin) * inverse_direction;
            double t1 = (high - origin) * inverse_direction;
            if (t0 > t1) {
                std::swap(t0, t1);
            }

            local_near = std::max(local_near, t0);
            t_max = std::min(t_max, t1);
            if (t_max <= local_near) {
                return false;
            }
        }

        if (hit_near != nullptr) {
            *hit_near = local_near;
        }
        return true;
    }
};

struct Triangle {
    Vec3 v0;
    Vec3 v1;
    Vec3 v2;
    int material_index = 0;
    int object_index = -1;
    Vec3 geometric_normal;
    double area = 0.0;
    Vec3 centroid;
    AABB bbox;

    static Triangle from_vertices(const Vec3& a, const Vec3& b, const Vec3& c, int material_index, int object_index = -1) {
        const Vec3 cross = (b - a).cross(c - a);
        const double triangle_area = cross.length() * 0.5;
        if (triangle_area <= 0.0) {
            throw std::runtime_error("Degenerate triangle detected");
        }

        return {
            a,
            b,
            c,
            material_index,
            object_index,
            cross.normalized(),
            triangle_area,
            (a + b + c) / 3.0,
            AABB::from_points({a, b, c}),
        };
    }
};

struct HitRecord {
    double t = 0.0;
    Vec3 position;
    Vec3 geometric_normal;
    Vec3 shading_normal;
    int triangle_index = -1;
    int material_index = -1;
    int object_index = -1;
};

struct Camera {
    Vec3 eye;
    Vec3 look_at;
    Vec3 up;
    double fov_degrees = 45.0;
    int width = 0;
    int height = 0;

    Ray generate_ray(double pixel_x, double pixel_y) const {
        if (width <= 0 || height <= 0) {
            throw std::runtime_error("Image resolution must be positive");
        }

        const double aspect = static_cast<double>(width) / static_cast<double>(height);
        const double theta = fov_degrees * kPi / 180.0;
        const double half_height = std::tan(theta * 0.5);
        const double half_width = aspect * half_height;

        const Vec3 forward = (look_at - eye).normalized();
        const Vec3 right = forward.cross(up).normalized();
        const Vec3 true_up = right.cross(forward).normalized();

        const double screen_x = ((pixel_x / static_cast<double>(width)) * 2.0 - 1.0) * half_width;
        const double screen_y = (1.0 - (pixel_y / static_cast<double>(height)) * 2.0) * half_height;
        const Vec3 direction = (forward + right * screen_x + true_up * screen_y).normalized();
        return {eye, direction};
    }
};

struct RenderSettings {
    int width = 0;
    int height = 0;
    int samples_per_pixel = 1;
    int max_depth = 8;
    int russian_roulette_depth = 3;
    Vec3 background;
};

struct BilateralFilterSettings {
    bool enabled = false;
    int radius = 1;
    double sigma_spatial = 1.0;
    double sigma_luminance = 0.2;
    double sigma_depth = 0.1;
    double sigma_normal = 0.25;
    std::string target = "secondary";
};

struct PostProcessSettings {
    std::string normalization = "max";
    double gamma = 2.2;
    double exposure = 1.0;
    double fixed_scale = 1.0;
    BilateralFilterSettings bilateral_filter;
};
