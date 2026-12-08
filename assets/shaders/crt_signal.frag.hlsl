// CRT pass 1: the tube's input signal. Box-filters the sRGB image down to the signal resolution
// (an N x N grid of bilinear taps over each signal pixel's footprint), averaging in linear light,
// plus a little analog snow. Output is linear.

#include "common.hlsli"

Texture2D<float4> src_tex : register(t0, space2);
SamplerState src_smp : register(s0, space2);

cbuffer Signal : register(b0, space3)
{
    float4 sizes;   // xy: source size in pixels, zw: signal size in pixels
    float4 params;  // x: taps per axis (1-8), y: noise amount, z: time in seconds, w: unused
};

float4 main(PSInput input) : SV_Target0
{
    int taps = (int)params.x;
    float2 footprint = 1.0 / sizes.zw;  // one signal pixel, in uv
    float2 tap_step = footprint / taps;
    float2 start = input.uv - 0.5 * footprint + 0.5 * tap_step;

    float3 sum = 0.0;
    for (int j = 0; j < taps; ++j)
    {
        for (int i = 0; i < taps; ++i)
        {
            float2 uv = start + tap_step * float2(i, j);
            sum += srgb_to_linear(src_tex.SampleLevel(src_smp, uv, 0.0).rgb);
        }
    }
    float3 c = sum / (taps * taps);

    float frame = floor(params.z * 60.0);
    float snow = hash12(input.uv * sizes.zw + frame * 17.31) - 0.5;
    c = max(c + params.y * snow, 0.0);
    return float4(c, 1.0);
}
