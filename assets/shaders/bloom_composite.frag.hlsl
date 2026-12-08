// Bloom composite: the scene plus `intensity` times the upsampled bloom (still HDR, before
// the tonemap).

#include "bloom.hlsli"

Texture2D<float4> scene_tex : register(t0, space2);
SamplerState scene_smp : register(s0, space2);
Texture2D<float4> bloom_tex : register(t1, space2);
SamplerState bloom_smp : register(s1, space2);

float4 main(PSInput input) : SV_Target0
{
    float3 scene = scene_tex.SampleLevel(scene_smp, input.uv, 0.0).rgb;
    return float4(scene + params.z * tent(bloom_tex, bloom_smp, input.uv), 1.0);
}
