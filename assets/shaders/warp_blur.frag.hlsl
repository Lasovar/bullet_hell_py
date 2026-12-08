// Warp motion blur: each pixel averages samples along the stars' motion (down the screen,
// fanning out from a point above it, like the perspective of the star planes). The player's
// ship stays sharp: the blur fades out near its screen position.

#include "common.hlsli"

Texture2D<float4> src_tex : register(t0, space2);
SamplerState src_smp : register(s0, space2);

cbuffer WarpBlur : register(b0, space3)
{
    float4 params;  // x: blur length (uv), y: aspect (w / h), zw: fan origin (uv)
    float4 focus;   // xy: player (uv), z: sharp radius (screen heights), w: unused
};

static const int TAPS = 16;

float4 main(PSInput input) : SV_Target0
{
    float2 uv = input.uv;
    float2 dir = normalize(uv - params.zw);
    float2 d = (uv - focus.xy) * float2(params.y, 1.0);
    float length_uv = params.x * smoothstep(focus.z, focus.z * 3.0, length(d));
    float3 sum = 0.0;
    [unroll]
    for (int i = 0; i < TAPS; ++i)
    {
        float s = (float(i) / float(TAPS - 1) - 0.5) * length_uv;
        sum += src_tex.SampleLevel(src_smp, uv + dir * s, 0.0).rgb;
    }
    return float4(sum / float(TAPS), 1.0);
}
