// Sky pass 1: the nebula, at a quarter of the scene resolution per axis (it is soft, and five
// fbm calls per pixel are the sky's main cost); background.frag samples it bilinearly.

#include "sky.hlsli"

static const float NEBULA_DEPTH = 1470.0;

// Domain-warped fbm clouds (warped twice), coloured by how much they were warped.
float3 nebula(float2 u)
{
    float2 p = u / nebula_b.w + nebula_c.w * 13.7;
    float drift = eye.w * 0.004;
    float2 q = float2(fbm(p + float2(0.0, drift)), fbm(p + float2(5.2, 1.3)));
    float2 r = float2(fbm(p + 3.2 * q + float2(1.7, 9.2) - drift),
                      fbm(p + 3.2 * q + float2(8.3, 2.8)));
    float f = fbm(p + 3.0 * r);
    float body = smoothstep(0.38, 0.85, f);
    float3 color = lerp(nebula_a.rgb, nebula_b.rgb, saturate(dot(q, q) * 0.9));
    color = lerp(color, nebula_c.rgb, smoothstep(0.55, 0.9, r.x * f * 1.5));
    return color * body * body * nebula_a.w;
}

float4 main(PSInput input) : SV_Target0
{
    float3 dir = ray_direction(input.uv);
    return float4(nebula(plane_hit(dir, NEBULA_DEPTH).xy) * (1.0 - 0.6 * motion.z), 1.0);
}
