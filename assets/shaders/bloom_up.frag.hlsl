// Bloom upsample: this level's downsample blended with the tent-filtered level below it.
// `scatter` sets how much the wide, blurry levels count (energy is kept: a lerp, not a sum).

#include "bloom.hlsli"

Texture2D<float4> low_tex : register(t0, space2);
SamplerState low_smp : register(s0, space2);
Texture2D<float4> level_tex : register(t1, space2);
SamplerState level_smp : register(s1, space2);

float4 main(PSInput input) : SV_Target0
{
    float3 level = level_tex.SampleLevel(level_smp, input.uv, 0.0).rgb;
    float3 low = tent(low_tex, low_smp, input.uv);
    return float4(lerp(level, low, params.w), 1.0);
}
