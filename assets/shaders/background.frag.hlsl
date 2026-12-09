// Sky pass 2: the procedural space backdrop, drawn first in the scene pass (no depth). Each
// pixel's view ray is intersected with planes below the gameplay plane: four star layers, a far
// nebula and, now and then, a distant spiral galaxy. Every plane scrolls the same world distance, so parallax comes
// from depth alone and follows the tilted camera's perspective. Stars leave a trail behind them
// whose length follows the scroll speed: invisible at cruise, long streaks during a warp.
// Sizes are in UI pixels (1/240 of the screen height): one star is about one CRT scanline.
// The nebula comes from pass 1 (nebula.frag, quarter resolution).

#include "sky.hlsli"

Texture2D<float4> nebula_tex : register(t0, space2);
SamplerState nebula_smp : register(s0, space2);

static const float GALAXY_DEPTH = 1176.0;
static const float GALAXY_PERIOD = 945.0;  // world units of scroll between galaxy slots
static const int MAX_TRAIL_CELLS = 12;
// Star layers: depth below the play plane, cell size (world units, ~11-14 UI px on screen),
// fraction of cells holding a star, brightness. Scaled with the camera distance (~176).
static const float4 LAYERS[4] = {
    float4(53.2, 6.72, 0.16, 1.0),
    float4(147.0, 9.24, 0.28, 0.75),
    float4(336.0, 13.86, 0.42, 0.55),
    float4(756.0, 30.52, 0.6, 0.42),
};

// The galaxy of the nearest slot along the scroll direction, if that slot has one.
float3 galaxy_at(float2 u)
{
    float slot = floor(u.y / GALAXY_PERIOD + 0.5);
    float seed = slot * 7.31 + nebula_c.w * 3.3;
    if (hash11(seed) >= galaxy.w)
    {
        return 0.0;
    }
    float2 centre = float2((hash11(seed + 1.1) - 0.5) * 756.0,
                           (slot + (hash11(seed + 2.2) - 0.5) * 0.3) * GALAXY_PERIOD);
    float radius = 115.0 + 95.0 * hash11(seed + 3.3);
    float angle = hash11(seed + 4.4) * TAU;
    float tilt = 0.35 + 0.45 * hash11(seed + 5.5);  // inclination: 1 = face-on
    float2 d = u - centre;
    float ca = cos(angle);
    float sa = sin(angle);
    float2 l = float2(ca * d.x + sa * d.y, (-sa * d.x + ca * d.y) / tilt) / radius;
    float r = length(l);
    if (r > 1.6)
    {
        return 0.0;
    }
    float theta = atan2(l.y, l.x);
    float arms = 0.5 + 0.5 * cos(2.0 * (theta - 2.4 * log(max(r, 1e-3))) - eye.w * 0.03);
    float dust = 0.55 + 0.45 * value_noise(l * 9.0 + seed);
    float disc = exp(-3.2 * r) * (0.2 + 0.8 * arms * arms * arms) * dust;
    float core = exp(-r * r * 45.0);
    float3 color = lerp(galaxy.rgb, float3(1.0, 0.86, 0.66), saturate(exp(-5.0 * r)));
    return color * (0.32 * disc + 0.9 * core) * smoothstep(1.6, 0.8, r);
}

float3 star_color(float h, float warp)
{
    float3 blue = float3(0.62, 0.74, 1.0);
    float3 white = float3(1.0, 0.96, 0.92);
    float3 warm = float3(1.0, 0.78, 0.52);
    float3 c = h < 0.5 ? lerp(blue, white, h * 2.0) : lerp(white, warm, h * 2.0 - 1.0);
    c = lerp(c, stars.rgb, stars.w);
    return lerp(c, float3(0.55, 0.7, 1.0), 0.6 * warp);  // blue-shifted at warp speed
}

// One layer of stars: at most one per cell, in clusters (density follows a coarse noise);
// trails reach back (+y) `motion.y` world units, spreading the star's light along them.
float3 star_layer(float3 dir, float4 layer, float index)
{
    float3 hit = plane_hit(dir, layer.x);
    float2 u = hit.xy;
    float cell = layer.y;
    float px = hit.z * motion.w;  // world units per UI pixel across the ray
    float squash = abs(dir.z);    // plane-y distances shrink by this on screen
    float trail = motion.y;
    float cx = floor(u.x / cell);
    float top = floor(u.y / cell);
    int cells = min(int(top - floor((u.y - trail) / cell)) + 1, MAX_TRAIL_CELLS);
    float spread = rsqrt(1.0 + 0.025 * trail / px);  // longer trails, dimmer per pixel
    // Clusters: the share of occupied cells follows a coarse noise (one sample per pixel and
    // layer: the few cells a trail spans are close together).
    float density = layer.z * saturate(0.25 + 1.3 * value_noise(float2(cx, top) * 0.13
                                                                + index * 7.7));
    float3 sum = 0.0;
    [loop]
    for (int k = 0; k < cells; ++k)
    {
        float2 id = float2(cx, top - k);
        float2 key = id + index * 131.0 + nebula_c.w * 17.0;
        float h = hash12(key);
        if (h >= density)
        {
            continue;  // empty cell
        }
        float magnitude = h / density;  // uniform 0..1
        float h2 = hash12(key + 17.31);
        float h3 = hash12(key + 41.97);
        float2 centre = (id + 0.2 + 0.6 * float2(h2, h3)) * cell;
        float bright = 0.03 + 0.8 * pow(1.0 - magnitude, 9.0);
        float sigma = 0.3 + 0.25 * pow(1.0 - magnitude, 4.0);  // UI px
        // Nearest point of the trail [centre, centre + (0, trail)].
        float along = clamp(u.y - centre.y, 0.0, trail);
        float2 d = (u - float2(centre.x, centre.y + along)) / px;
        d.y *= squash;
        float head = 3.0 * sigma * px / squash;  // world units the star's own glow covers
        float fade = 1.0 - along / (trail + head);
        fade *= fade * lerp(1.0, spread, saturate(along / head));  // bright head, dim trail
        float twinkle = 1.0 + 0.35 * sin(eye.w * (1.3 + 3.0 * h2) + h3 * 40.0) * step(0.6, h3);
        float glow = exp(-0.5 * dot(d, d) / (sigma * sigma));
        sum += star_color(hash12(key + 73.13), motion.z) * (bright * twinkle * fade * glow);
    }
    return sum * layer.w;
}

float4 main(PSInput input) : SV_Target0
{
    float3 dir = ray_direction(input.uv);
    float warp = motion.z;
    float3 c = space.rgb;
    c += nebula_tex.SampleLevel(nebula_smp, input.uv, 0.0).rgb;
    if (galaxy.w > 0.0)
    {
        c += galaxy_at(plane_hit(dir, GALAXY_DEPTH).xy) * (1.0 - 0.5 * warp);
    }
    float3 s = 0.0;
    [unroll]
    for (int i = 0; i < 4; ++i)
    {
        s += star_layer(dir, LAYERS[i], float(i));
    }
    c += s * (space.w * (1.0 + 0.8 * warp));
    return float4(c, 1.0);
}
