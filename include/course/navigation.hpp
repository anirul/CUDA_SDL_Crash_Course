#pragma once
#include "course/core.hpp"

namespace course {
// Rendering and hit testing share this rectangle so letterboxing cannot shift the zoom anchor.
struct ImageRect {
    float x, y, w, h;
};
inline ImageRect fitted_image(float x, float y, float w, float h, int iw, int ih) {
    if (w <= 0 || h <= 0 || iw <= 0 || ih <= 0)
        return {x, y, 0, 0};
    float scale = std::min(w / iw, h / ih);
    return {x + (w - iw * scale) / 2, y + (h - ih * scale) / 2, iw * scale, ih * scale};
}
inline bool contains(ImageRect image, float x, float y) {
    return image.w > 0 && image.h > 0 && x >= image.x && y >= image.y && x < image.x + image.w &&
           y < image.y + image.h;
}
inline bool zoom_mandelbrot_at(Params &p, ImageRect image, float x, float y, float steps) {
    if (!contains(image, x, y) || !std::isfinite(steps))
        return false;
    float next =
        std::clamp(p.zoom * std::pow(1.2f, std::clamp(steps, -20.0f, 20.0f)), 0.001f, 1000000.0f);
    if (next == p.zoom)
        return false;
    // The complex coordinate under the cursor must be identical before and after zooming.
    double u = (x - image.x) / image.w, v = (y - image.y) / image.h;
    double change = 1.0 / p.zoom - 1.0 / next;
    p.center_x = static_cast<float>(p.center_x + (3.0 * u - 1.5) * change);
    p.center_y = static_cast<float>(p.center_y + (2.0 * v - 1.0) * change);
    p.zoom = next;
    return true;
}
inline void rotate_camera(Params &p, float yaw, float pitch) {
    constexpr float turn = 6.28318530718f;
    p.yaw = std::remainder(p.yaw + yaw, turn);
    p.pitch = std::clamp(p.pitch + pitch, -1.4f, 1.4f);
}
inline void look_by_mouse(Params &p, float dx, float dy) {
    constexpr float sensitivity = 0.004f; // radians per window-coordinate pixel
    // Screen Y points down; looking upward increases camera pitch.
    rotate_camera(p, dx * sensitivity, -dy * sensitivity);
}
inline void move_camera(Params &p, float forward, float right) {
    // Use the exact frame that generates the rays, including pitch when moving forward.
    auto basis = camera_basis(p);
    Vec3 delta = basis.forward * forward + basis.right * right;
    p.camera_x += delta.x;
    p.camera_y += delta.y;
    p.camera_z += delta.z;
}
struct CameraInput {
    bool forward = false, backward = false, left = false, right = false;
    bool look_left = false, look_right = false, look_up = false, look_down = false;
};
inline void update_camera(Params &p, const CameraInput &input, float seconds) {
    if (!std::isfinite(seconds) || seconds <= 0)
        return;
    // Allow slow CPU frames, but bound jumps after a long stall (e.g. window resizing).
    seconds = std::min(seconds, 0.5f);
    constexpr float move_speed = 3.0f; // world units per second
    constexpr float turn_speed = 1.5f; // radians per second
    rotate_camera(p, (input.look_right - input.look_left) * turn_speed * seconds,
                  (input.look_up - input.look_down) * turn_speed * seconds);
    float forward = input.forward - input.backward;
    float right = input.right - input.left;
    // Opposite keys cancel; diagonal movement has the same speed as a single direction.
    float length = std::sqrt(forward * forward + right * right);
    if (length > 0) {
        float distance = move_speed * seconds / length;
        move_camera(p, forward * distance, right * distance);
    }
}
} // namespace course
