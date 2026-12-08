// Bloom downsample (each level half the previous): the 13-tap filter from "Next Generation Post
// Processing in Call of Duty: Advanced Warfare" (five overlapping 2x2 boxes), which keeps the
// chain free of the blocky aliasing a plain 2x2 average shows on moving highlights.

#include "bloom.hlsli"

Texture2D<float4> src_tex : register(t0, space2);
SamplerState src_smp : register(s0, space2);

float3 tap(float2 uv, float2 t, float x, float y)
{
    return src_tex.SampleLevel(src_smp, uv + t * float2(x, y), 0.0).rgb;
}

float4 main(PSInput input) : SV_Target0
{
    float2 t = texel_size(src_tex);
    float2 uv = input.uv;
    float3 c = tap(uv, t, 0.0, 0.0) * 0.125;
    c += (tap(uv, t, -2.0, -2.0) + tap(uv, t, 2.0, -2.0)
          + tap(uv, t, -2.0, 2.0) + tap(uv, t, 2.0, 2.0)) * 0.03125;
    c += (tap(uv, t, 0.0, -2.0) + tap(uv, t, -2.0, 0.0)
          + tap(uv, t, 2.0, 0.0) + tap(uv, t, 0.0, 2.0)) * 0.0625;
    c += (tap(uv, t, -1.0, -1.0) + tap(uv, t, 1.0, -1.0)
          + tap(uv, t, -1.0, 1.0) + tap(uv, t, 1.0, 1.0)) * 0.125;
    return float4(c, 1.0);
}
