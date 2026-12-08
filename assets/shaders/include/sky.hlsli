// The sky's shared parts: the Background uniform block (pushed to both sky passes), view rays,
// plane intersections and value-noise fbm. See background.frag.hlsl.
#ifndef SKY_HLSLI
#define SKY_HLSLI

#include "common.hlsli"

cbuffer Background : register(b0, space3)
{
    row_major float4x4 inv_view_proj;  // NDC (depth 0..1) -> world
    float4 eye;       // xyz: camera position, w: time (s)
    float4 motion;    // x: scroll distance, y: trail length (world units), z: warp 0..1,
                      // w: radians per UI pixel
    float4 space;     // rgb: deep-space colour, w: star brightness
    float4 nebula_a;  // rgb: nebula body colour, w: strength
    float4 nebula_b;  // rgb: second colour, w: feature size (world units)
    float4 nebula_c;  // rgb: highlight colour, w: seed
    float4 galaxy;    // rgb: arm tint, w: chance of a galaxy per slot (0 = never)
    float4 stars;     // rgb: tint, w: tint amount
};

static const float TAU = 6.2831853;

float3 ray_direction(float2 uv)
{
    float2 ndc = float2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    float4 far_point = mul(inv_view_proj, float4(ndc, 1.0, 1.0));
    return normalize(far_point.xyz / far_point.w - eye.xyz);
}

// Where the ray meets the plane `depth` below the play plane: xy in scrolled plane coordinates
// (stars are fixed there), z the distance along the ray.
float3 plane_hit(float3 dir, float depth)
{
    float t = (eye.z + depth) / max(-dir.z, 1e-4);
    float2 p = eye.xy + t * dir.xy;
    return float3(p.x, p.y + motion.x, t);
}

float value_noise(float2 p)
{
    float2 i = floor(p);
    float2 f = frac(p);
    float2 w = f * f * (3.0 - 2.0 * f);
    float a = hash12(i);
    float b = hash12(i + float2(1.0, 0.0));
    float c = hash12(i + float2(0.0, 1.0));
    float d = hash12(i + float2(1.0, 1.0));
    return lerp(lerp(a, b, w.x), lerp(c, d, w.x), w.y);
}

float fbm(float2 p)
{
    float sum = 0.0;
    float amplitude = 0.5;
    [unroll]
    for (int i = 0; i < 5; ++i)
    {
        sum += amplitude * value_noise(p);
        p = float2(1.6 * p.x - 1.2 * p.y, 1.2 * p.x + 1.6 * p.y) + 17.13;  // rotate, x2
        amplitude *= 0.5;
    }
    return sum / 0.96875;
}

#endif
