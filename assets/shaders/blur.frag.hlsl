// Separable 9-tap Gaussian blur along one axis (run twice: horizontal, then vertical).
// The target may be smaller than the source: bilinear taps then also downsample.

#include "common.hlsli"

Texture2D<float4> src_tex : register(t0, space2);
SamplerState src_smp : register(s0, space2);

cbuffer Blur : register(b0, space3)
{
    float4 params;  // xy: uv offset between taps (direction x spacing), z: sigma in taps, w: unused
};

float4 main(PSInput input) : SV_Target0
{
    float inv_two_sigma2 = 0.5 / (params.z * params.z);
    float3 sum = 0.0;
    float weight_sum = 0.0;
    [unroll]
    for (int i = -4; i <= 4; ++i)
    {
        float w = exp(-(i * i) * inv_two_sigma2);
        sum += w * src_tex.SampleLevel(src_smp, input.uv + params.xy * i, 0.0).rgb;
        weight_sum += w;
    }
    return float4(sum / weight_sum, 1.0);
}
